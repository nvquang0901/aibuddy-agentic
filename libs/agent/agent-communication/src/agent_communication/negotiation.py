"""Capability Negotiation - Protocol for agents to negotiate capabilities."""

import asyncio
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set

import structlog
from pydantic import BaseModel, Field

from agent_communication.models import (
    Negotiation,
    NegotiationProposal,
    NegotiationStatus,
    Message,
    MessageType,
    Capability,
)
from agent_communication.bus import MessageBus, get_message_bus
from agent_communication.card import AgentCardManager, get_card_manager

logger = structlog.get_logger(__name__)


class NegotiationStrategy(BaseModel):
    """Strategy for negotiation."""

    # Acceptance criteria
    min_acceptable_capabilities: int = Field(default=1)
    required_capabilities: List[str] = Field(default_factory=list)

    # Concession settings
    max_concession_rounds: int = Field(default=5)
    concession_rate: float = Field(default=0.2, ge=0, le=1)

    # Timing
    proposal_timeout: float = Field(default=30.0)
    negotiation_timeout: float = Field(default=300.0)

    # Behavior
    auto_accept_if_match: bool = Field(default=True)
    allow_counter_proposals: bool = Field(default=True)


class NegotiationResult(BaseModel):
    """Result of negotiation."""

    negotiation_id: str
    success: bool
    status: NegotiationStatus
    agreement: Optional[Dict[str, Any]] = None
    rounds: int = 0
    participants: List[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    error: Optional[str] = None


class CapabilityNegotiator:
    """Handles capability negotiation between agents."""

    def __init__(
        self,
        agent_id: str,
        my_capabilities: List[Capability],
        strategy: Optional[NegotiationStrategy] = None,
        bus: Optional[MessageBus] = None,
        card_manager: Optional[AgentCardManager] = None,
    ):
        """Initialize negotiator.

        Args:
            agent_id: This agent's ID
            my_capabilities: Capabilities this agent can offer
            strategy: Negotiation strategy
            bus: Message bus
            card_manager: Agent card manager
        """
        self.agent_id = agent_id
        self.my_capabilities = {c.name: c for c in my_capabilities}
        self.strategy = strategy or NegotiationStrategy()
        self.bus = bus or get_message_bus()
        self.card_manager = card_manager or get_card_manager()

        self._active_negotiations: Dict[str, Negotiation] = {}
        self._negotiation_futures: Dict[str, asyncio.Future] = {}
        self._accepted_agreements: Dict[str, Dict[str, Any]] = {}
        self._listeners: List[Callable] = []

        # Metrics
        self._initiated_count = 0
        self._received_count = 0
        self._accepted_count = 0
        self._rejected_count = 0

    async def start(self):
        """Start listening for negotiation messages."""
        self.bus.subscribe(
            subscriber_id=self.agent_id,
            handler=self._handle_negotiation_message,
            message_types=[MessageType.NEGOTIATION],
        )
        logger.info("Capability negotiator started", agent_id=self.agent_id)

    async def stop(self):
        """Stop negotiator."""
        self.bus.unsubscribe(self.agent_id)
        logger.info("Capability negotiator stopped", agent_id=self.agent_id)

    async def negotiate(
        self,
        target_agent_id: str,
        requested_capabilities: List[str],
        offered_capabilities: Optional[List[str]] = None,
        terms: Optional[Dict[str, Any]] = None,
    ) -> NegotiationResult:
        """Initiate negotiation with another agent.

        Args:
            target_agent_id: Target agent ID
            requested_capabilities: Capabilities we need
            offered_capabilities: Capabilities we offer in exchange
            terms: Additional terms

        Returns:
            NegotiationResult
        """
        start_time = datetime.utcnow()
        self._initiated_count += 1

        # Create negotiation
        negotiation = Negotiation(
            initiator_id=self.agent_id,
            participant_ids=[self.agent_id, target_agent_id],
            topic="capability_exchange",
            objective=f"Request: {requested_capabilities}",
            timeout_seconds=self.strategy.negotiation_timeout,
        )

        # Create initial proposal
        proposal = NegotiationProposal(
            proposer_id=self.agent_id,
            recipient_id=target_agent_id,
            negotiation_id=negotiation.id,
            requested_capabilities=requested_capabilities,
            offered_capabilities=offered_capabilities or list(self.my_capabilities.keys()),
            terms=terms or {},
            expires_at=datetime.utcnow() + timedelta(seconds=self.strategy.proposal_timeout),
        )

        negotiation.proposals.append(proposal)
        negotiation.status = NegotiationStatus.PROPOSED

        self._active_negotiations[negotiation.id] = negotiation

        # Create completion future
        completion_future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._negotiation_futures[negotiation.id] = completion_future

        # Send proposal message
        message = Message(
            type=MessageType.NEGOTIATION,
            sender_id=self.agent_id,
            recipient_id=target_agent_id,
            subject="capability_negotiation",
            body={
                "action": "propose",
                "negotiation": negotiation.model_dump(),
                "proposal": proposal.model_dump(),
            },
        )

        await self.bus.send(message)
        await self._notify_listeners("proposed", negotiation)

        logger.info(
            "Negotiation initiated",
            negotiation_id=negotiation.id,
            target=target_agent_id,
            requested=requested_capabilities,
        )

        # Wait for result
        try:
            result = await asyncio.wait_for(
                completion_future,
                timeout=self.strategy.negotiation_timeout,
            )

            duration = (datetime.utcnow() - start_time).total_seconds() * 1000

            return NegotiationResult(
                negotiation_id=negotiation.id,
                success=result.get("success", False),
                status=NegotiationStatus(result.get("status", "expired")),
                agreement=result.get("agreement"),
                rounds=len(negotiation.proposals),
                participants=negotiation.participant_ids,
                duration_ms=duration,
            )

        except asyncio.TimeoutError:
            negotiation.status = NegotiationStatus.EXPIRED
            return NegotiationResult(
                negotiation_id=negotiation.id,
                success=False,
                status=NegotiationStatus.EXPIRED,
                rounds=len(negotiation.proposals),
                participants=negotiation.participant_ids,
                duration_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
                error="Negotiation timeout",
            )

    async def _handle_negotiation_message(self, message: Message):
        """Handle incoming negotiation message.

        Args:
            message: Negotiation message
        """
        body = message.body
        action = body.get("action")

        if action == "propose":
            await self._handle_proposal(message)
        elif action == "counter":
            await self._handle_counter_proposal(message)
        elif action == "accept":
            await self._handle_acceptance(message)
        elif action == "reject":
            await self._handle_rejection(message)

    async def _handle_proposal(self, message: Message):
        """Handle incoming proposal.

        Args:
            message: Proposal message
        """
        self._received_count += 1

        negotiation_data = message.body.get("negotiation", {})
        proposal_data = message.body.get("proposal", {})

        negotiation = Negotiation.model_validate(negotiation_data)
        proposal = NegotiationProposal.model_validate(proposal_data)

        logger.info(
            "Received negotiation proposal",
            negotiation_id=negotiation.id,
            from_agent=message.sender_id,
            requested=proposal.requested_capabilities,
        )

        self._active_negotiations[negotiation.id] = negotiation

        # Check if proposal is expired
        if proposal.is_expired:
            await self._send_rejection(
                negotiation.id,
                message.sender_id,
                "Proposal expired",
            )
            return

        # Evaluate proposal
        can_provide = self._can_provide_capabilities(proposal.requested_capabilities)
        wants_offered = self._wants_capabilities(proposal.offered_capabilities)

        if can_provide and (self.strategy.auto_accept_if_match or wants_offered):
            # Accept
            agreement = {
                "provided_by_us": [c for c in proposal.requested_capabilities if c in self.my_capabilities],
                "received_from_them": proposal.offered_capabilities,
                "terms": proposal.terms,
            }
            await self._send_acceptance(negotiation.id, message.sender_id, agreement)
            self._accepted_agreements[negotiation.id] = agreement
            self._accepted_count += 1
            await self._notify_listeners("accepted", negotiation)

        elif self.strategy.allow_counter_proposals:
            # Make counter-proposal
            counter_offer = self._create_counter_proposal(proposal)
            if counter_offer:
                await self._send_counter_proposal(
                    negotiation.id,
                    message.sender_id,
                    counter_offer,
                )
            else:
                await self._send_rejection(
                    negotiation.id,
                    message.sender_id,
                    "Cannot fulfill request",
                )
                self._rejected_count += 1
        else:
            await self._send_rejection(
                negotiation.id,
                message.sender_id,
                "Cannot fulfill request",
            )
            self._rejected_count += 1

    async def _handle_counter_proposal(self, message: Message):
        """Handle counter-proposal.

        Args:
            message: Counter-proposal message
        """
        negotiation_id = message.body.get("negotiation_id")
        proposal_data = message.body.get("proposal", {})

        if negotiation_id not in self._active_negotiations:
            return

        negotiation = self._active_negotiations[negotiation_id]
        proposal = NegotiationProposal.model_validate(proposal_data)

        negotiation.proposals.append(proposal)
        negotiation.status = NegotiationStatus.COUNTER_PROPOSED

        logger.info(
            "Received counter-proposal",
            negotiation_id=negotiation_id,
            round=len(negotiation.proposals),
        )

        # Check round limit
        if len(negotiation.proposals) > self.strategy.max_concession_rounds:
            await self._send_rejection(
                negotiation_id,
                message.sender_id,
                "Max negotiation rounds exceeded",
            )
            self._complete_negotiation(negotiation_id, False, "max_rounds_exceeded")
            return

        # Evaluate counter-proposal
        can_accept = self._evaluate_counter_proposal(proposal)

        if can_accept:
            agreement = {
                "provided_by_us": proposal.offered_capabilities,
                "received_from_them": proposal.requested_capabilities,
                "terms": proposal.terms,
            }
            await self._send_acceptance(negotiation_id, message.sender_id, agreement)
            self._complete_negotiation(negotiation_id, True, "accepted", agreement)
        else:
            # Make another counter-proposal or reject
            counter = self._create_counter_proposal(proposal)
            if counter:
                await self._send_counter_proposal(
                    negotiation_id,
                    message.sender_id,
                    counter,
                )
            else:
                await self._send_rejection(
                    negotiation_id,
                    message.sender_id,
                    "Cannot reach agreement",
                )
                self._complete_negotiation(negotiation_id, False, "rejected")

    async def _handle_acceptance(self, message: Message):
        """Handle acceptance.

        Args:
            message: Acceptance message
        """
        negotiation_id = message.body.get("negotiation_id")
        agreement = message.body.get("agreement", {})

        self._accepted_count += 1

        logger.info(
            "Negotiation accepted",
            negotiation_id=negotiation_id,
            agreement=agreement,
        )

        self._accepted_agreements[negotiation_id] = agreement
        self._complete_negotiation(negotiation_id, True, "accepted", agreement)
        await self._notify_listeners("agreement_reached", self._active_negotiations.get(negotiation_id))

    async def _handle_rejection(self, message: Message):
        """Handle rejection.

        Args:
            message: Rejection message
        """
        negotiation_id = message.body.get("negotiation_id")
        reason = message.body.get("reason", "Unknown")

        self._rejected_count += 1

        logger.info(
            "Negotiation rejected",
            negotiation_id=negotiation_id,
            reason=reason,
        )

        self._complete_negotiation(negotiation_id, False, "rejected", error=reason)

    def _can_provide_capabilities(self, requested: List[str]) -> bool:
        """Check if we can provide requested capabilities.

        Args:
            requested: Requested capability names

        Returns:
            True if we can provide all required
        """
        required = set(self.strategy.required_capabilities)
        have = set(self.my_capabilities.keys())

        # Check if we have what they need
        can_provide = set(requested) & have
        return len(can_provide) >= self.strategy.min_acceptable_capabilities

    def _wants_capabilities(self, offered: List[str]) -> bool:
        """Check if we want any offered capabilities.

        Args:
            offered: Offered capability names

        Returns:
            True if we want any
        """
        # Simple check - we want what we don't have
        have = set(self.my_capabilities.keys())
        want = set(offered) - have
        return len(want) > 0

    def _evaluate_counter_proposal(self, proposal: NegotiationProposal) -> bool:
        """Evaluate a counter-proposal.

        Args:
            proposal: Counter-proposal

        Returns:
            True if acceptable
        """
        # Check if we can provide what they request
        can_provide = self._can_provide_capabilities(proposal.requested_capabilities)

        # Check if what they offer is useful
        wants = self._wants_capabilities(proposal.offered_capabilities)

        return can_provide and wants

    def _create_counter_proposal(
        self,
        original: NegotiationProposal,
    ) -> Optional[Dict[str, Any]]:
        """Create a counter-proposal.

        Args:
            original: Original proposal

        Returns:
            Counter-proposal data or None
        """
        # Calculate what we can actually provide
        can_provide = [
            c for c in original.requested_capabilities
            if c in self.my_capabilities
        ]

        if not can_provide:
            return None

        # What we want in return (concession from original offer)
        available_from_them = original.offered_capabilities
        concession_count = int(len(available_from_them) * (1 - self.strategy.concession_rate))
        want_from_them = available_from_them[:max(1, concession_count)]

        return {
            "requested_capabilities": want_from_them,
            "offered_capabilities": can_provide,
            "terms": original.terms,
        }

    async def _send_acceptance(
        self,
        negotiation_id: str,
        recipient_id: str,
        agreement: Dict[str, Any],
    ):
        """Send acceptance message."""
        message = Message(
            type=MessageType.NEGOTIATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={
                "action": "accept",
                "negotiation_id": negotiation_id,
                "agreement": agreement,
            },
        )
        await self.bus.send(message)

    async def _send_rejection(
        self,
        negotiation_id: str,
        recipient_id: str,
        reason: str,
    ):
        """Send rejection message."""
        message = Message(
            type=MessageType.NEGOTIATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={
                "action": "reject",
                "negotiation_id": negotiation_id,
                "reason": reason,
            },
        )
        await self.bus.send(message)

    async def _send_counter_proposal(
        self,
        negotiation_id: str,
        recipient_id: str,
        proposal_data: Dict[str, Any],
    ):
        """Send counter-proposal."""
        proposal = NegotiationProposal(
            proposer_id=self.agent_id,
            recipient_id=recipient_id,
            negotiation_id=negotiation_id,
            requested_capabilities=proposal_data.get("requested_capabilities", []),
            offered_capabilities=proposal_data.get("offered_capabilities", []),
            terms=proposal_data.get("terms", {}),
            expires_at=datetime.utcnow() + timedelta(seconds=self.strategy.proposal_timeout),
        )

        message = Message(
            type=MessageType.NEGOTIATION,
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            body={
                "action": "counter",
                "negotiation_id": negotiation_id,
                "proposal": proposal.model_dump(),
            },
        )
        await self.bus.send(message)

    def _complete_negotiation(
        self,
        negotiation_id: str,
        success: bool,
        status: str,
        agreement: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        """Complete a negotiation."""
        if negotiation_id in self._negotiation_futures:
            future = self._negotiation_futures.pop(negotiation_id)
            if not future.done():
                future.set_result({
                    "success": success,
                    "status": status,
                    "agreement": agreement,
                    "error": error,
                })

        if negotiation_id in self._active_negotiations:
            negotiation = self._active_negotiations[negotiation_id]
            negotiation.status = NegotiationStatus(status) if status in [s.value for s in NegotiationStatus] else NegotiationStatus.EXPIRED
            negotiation.completed_at = datetime.utcnow()
            if agreement:
                negotiation.final_agreement = agreement

    def get_agreement(self, negotiation_id: str) -> Optional[Dict[str, Any]]:
        """Get accepted agreement.

        Args:
            negotiation_id: Negotiation ID

        Returns:
            Agreement or None
        """
        return self._accepted_agreements.get(negotiation_id)

    def add_listener(self, callback: Callable):
        """Add event listener."""
        self._listeners.append(callback)

    async def _notify_listeners(self, event_type: str, negotiation: Optional[Negotiation]):
        """Notify listeners."""
        for listener in self._listeners:
            try:
                if asyncio.iscoroutinefunction(listener):
                    await listener(event_type, negotiation)
                else:
                    listener(event_type, negotiation)
            except Exception as e:
                logger.warning(f"Listener error: {e}")

    def get_metrics(self) -> Dict[str, Any]:
        """Get negotiator metrics."""
        return {
            "initiated": self._initiated_count,
            "received": self._received_count,
            "accepted": self._accepted_count,
            "rejected": self._rejected_count,
            "active": len(self._active_negotiations),
            "agreements": len(self._accepted_agreements),
            "success_rate": self._accepted_count / (self._initiated_count + self._received_count) if (self._initiated_count + self._received_count) > 0 else 0,
        }

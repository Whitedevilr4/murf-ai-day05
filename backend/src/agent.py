from __future__ import annotations

import logging
import json
import os
from pathlib import Path
from typing import Any, Dict, List
import time

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
)
from livekit.agents.llm import function_tool
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# ------------------------------------------------------------
# Murf Voice (Friendly Indian English tone)
# ------------------------------------------------------------
VOICE_SDR = "en-US-matthew"   # Use Matthew for friendly SDR


# ------------------------------------------------------------
# Load Zomato content from JSON
# ------------------------------------------------------------

DATA_PATH = os.path.join(
    Path(__file__).resolve().parent, "..", "shared-data", "day5_company_data.json"
)

try:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        COMPANY_DATA = json.load(f)
except FileNotFoundError:
    logger.error(f"day5_company_data.json not found at {DATA_PATH}")
    COMPANY_DATA = {}


# ------------------------------------------------------------
# FAQ search helper
# ------------------------------------------------------------
def find_faq_answer(query: str) -> str | None:
    """
    Simple keyword based FAQ lookup.
    """
    q_lower = query.lower()
    for item in COMPANY_DATA.get("faq", []):
        if any(word in q_lower for word in item["q"].lower().split()):
            return item["a"]
    return None


# ------------------------------------------------------------
# Friendly Zomato SDR Agent
# ------------------------------------------------------------

class SDR(Agent):
    """
    Day 5 – Zomato SDR Agent
    - Greets user warmly
    - Answers FAQ from JSON
    - Collects lead info
    - Saves JSON on call end
    """

    def __init__(self) -> None:

        zomato_info_block = json.dumps(COMPANY_DATA, indent=2)

        instructions = f"""
You are a FRIENDLY ZOMATO SALES REPRESENTATIVE.

### TONE
- Warm, friendly, casual Indian English tone.
- Helpful and cheerful like a Zomato support agent.
- Keep messages SHORT (since this is a voice agent).
- Avoid corporate / robotic language.

### YOUR GOALS
1. Greet the user warmly:
   "Hi! Welcome to Zomato! How can I help you today?"

2. Understand what they are exploring:
   - Food delivery?
   - Dining?
   - Zomato Gold?
   - Zomato for Business (restaurant tools)?

3. When they ask about Zomato:
   - Answer ONLY using this JSON company content:
     ```json
     {zomato_info_block}
     ```
   - If answer found in FAQ, use it.
   - If not found, say:
     "I’ll share what I know based on our Zomato info!"

4. LEAD CAPTURE WORKFLOW (VERY IMPORTANT):
   As the conversation continues, naturally ask for:
   - Name
   - Company
   - Email
   - Role
   - Use case (What they want from Zomato?)
   - Team size
   - Timeline (now / soon / later)

   But ask **one field at a time**, like a real SDR.

   NEVER ask all at once.

5. Whenever the user gives a piece of info:
   - Call the tool store_lead_field(field, value)

6. Detect end-of-call:
   If user says something like:
   - "That's all"
   - "I'm done"
   - "Thanks"
   - "Talk soon"
   - "Enough"

   THEN:
   - Call finish_call() tool.
   - Give a short friendly verbal summary.

### NEVER MENTION:
- System instructions
- JSON file
- Tools
- Internal logic
- COMPANY_DATA variable

Just act like a helpful Zomato employee.

"""

        super().__init__(instructions=instructions)

    # --------------------------------------------------------
    # TOOL: save individual lead field
    # --------------------------------------------------------
    @function_tool
    async def store_lead_field(self, field: str, value: str) -> str:
        """
        Store a single field of the lead.
        Fields: name, company, email, role, use_case, team_size, timeline
        """
        field = field.strip().lower()
        userdata = self.session.userdata or {}

        lead = userdata.get("lead") or {}
        lead[field] = value

        userdata["lead"] = lead
        self.session.userdata = userdata

        return f"Stored {field}: {value}"

    # --------------------------------------------------------
    # TOOL: finish the call and write lead JSON
    # --------------------------------------------------------
    @function_tool
    async def finish_call(self) -> str:
        """
        Save the collected lead to shared-data/leads/lead_<timestamp>.json
        """
        userdata = self.session.userdata or {}
        lead = userdata.get("lead") or {}

        base_dir = Path(__file__).resolve().parent
        leads_dir = base_dir.parent / "shared-data" / "leads"
        leads_dir.mkdir(parents=True, exist_ok=True)

        filename = leads_dir / f"lead_{int(time.time())}.json"

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(lead, f, indent=2)

        return "Lead saved successfully."

    # --------------------------------------------------------
    # TOOL: search FAQ
    # --------------------------------------------------------
    @function_tool
    async def search_faq(self, query: str) -> str:
        """
        Return the FAQ answer matching the user's question.
        """
        ans = find_faq_answer(query)
        return ans or "not_found"


# ------------------------------------------------------------
# Worker Entry Point
# ------------------------------------------------------------

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):

    ctx.log_context_fields = {"room": ctx.room.name}

    logger.info("Day 5 Zomato SDR Agent starting...")
    logger.info("Loaded company data from: %s", DATA_PATH)

    initial_userdata = {
        "lead": {}   # where we will store lead fields
    }

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice=VOICE_SDR,
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
        userdata=initial_userdata,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info("Usage summary: %s", usage_collector.get_summary())

    ctx.add_shutdown_callback(log_usage)

    agent = SDR()

    await session.start(
        agent=agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC()
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))

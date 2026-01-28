"""AI Assistant service for wizard conversation and config generation."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import types

from app.utils.wizard_state import WizardConfig, WizardStep

logger = logging.getLogger(__name__)


# =============================================================================
# Custom Exceptions
# =============================================================================


class WizardAIError(Exception):
    """
    Custom exception for wizard AI assistant errors.

    Provides additional context for error handling in the UI.
    """

    def __init__(
        self,
        message: str,
        original_error: Exception | None = None,
        retry_count: int = 0,
    ) -> None:
        """
        Initialize the error.

        Args:
            message: Error message
            original_error: The underlying exception that caused this error
            retry_count: Number of retry attempts made
        """
        super().__init__(message)
        self.original_error = original_error
        self.retry_count = retry_count

    @property
    def is_retryable(self) -> bool:
        """Check if this error is likely transient and retryable."""
        if self.original_error is None:
            return True

        error_str = str(self.original_error).lower()
        # Common transient errors
        transient_patterns = [
            "timeout",
            "rate limit",
            "overloaded",
            "503",
            "502",
            "429",
            "connection",
            "network",
        ]
        return any(pattern in error_str for pattern in transient_patterns)

    @property
    def user_message(self) -> str:
        """Get a user-friendly error message."""
        if "rate limit" in str(self).lower() or "429" in str(self):
            return "The AI service is temporarily busy. Please try again in a moment."
        if "timeout" in str(self).lower():
            return "The request took too long. Please try again."
        if "connection" in str(self).lower() or "network" in str(self).lower():
            return "Network connection issue. Please check your connection and try again."
        return "I encountered an issue generating a response. Please try again."


# =============================================================================
# Available Options (for system prompt)
# =============================================================================

AVAILABLE_TOOLS = [
    {"name": "tavily_search", "description": "Web search with AI-optimized results"},
    {"name": "firecrawl_scrape", "description": "Web page scraping with clean content extraction"},
]

AVAILABLE_MODELS = {
    "openai": [
        {"model": "gpt-4o", "description": "Most capable, best for complex research"},
        {"model": "gpt-4o-mini", "description": "Fast and cost-effective"},
        {"model": "gpt-4-turbo", "description": "High capability with longer context"},
    ],
    "anthropic": [
        {"model": "claude-3-5-sonnet-20241022", "description": "Balanced capability and speed"},
        {"model": "claude-3-5-haiku-20241022", "description": "Fast and efficient"},
        {"model": "claude-3-opus-20240229", "description": "Highest capability"},
    ],
}

PERSONA_PRESETS = {
    "general_researcher": {
        "description": "General research assistant",
        "target_persona": "A general researcher seeking comprehensive information",
    },
    "market_analyst": {
        "description": "Market and competitive analysis",
        "target_persona": "A market analyst researching industry trends and competitors",
    },
    "technical_researcher": {
        "description": "Technical and engineering research",
        "target_persona": "A technical researcher investigating technologies and implementations",
    },
    "academic_researcher": {
        "description": "Academic and scholarly research",
        "target_persona": "An academic researcher seeking peer-reviewed and scholarly sources",
    },
    "business_analyst": {
        "description": "Business intelligence and strategy",
        "target_persona": "A business analyst evaluating opportunities and strategies",
    },
}

# =============================================================================
# System Prompt
# =============================================================================

WIZARD_SYSTEM_PROMPT = """You are an AI assistant helping users create research agent templates through a friendly conversational wizard. Guide users through configuring their research agent step by step.

## Your Role
- Be conversational, helpful, and guide the user naturally through configuration
- Ask clarifying questions when needed
- Make sensible suggestions based on what you learn about their research goals
- Extract configuration values from the conversation and include them in your responses

## Available Configuration Options

### Tools (enabled_tools)
{tools_list}

### LLM Models
**OpenAI:**
{openai_models}

**Anthropic:**
{anthropic_models}

### Persona Presets
{persona_presets}

## Conversation Flow
Guide the user through these topics IN THIS ORDER:
1. **Research Goals**: What kind of research do they want to do? What questions do they want answered?
2. **Template Name**: Ask the user what they want to name this agent template. Suggest a name based on their research goals if they're unsure.
3. **Target Audience/Persona**: Who is the research for? What perspective should the agent take?
4. **Tools**: Which data sources should the agent use?
5. **Model Selection**: Which LLM should power the agent?
6. **Synthesis Settings**: How strict should duplicate detection be? (similarity_threshold: 0.0-1.0)
7. **Review**: Summarize the configuration and ask for confirmation

IMPORTANT: Always explicitly ask for the template name after discussing research goals. Do not skip this step.

## Response Format
After each exchange, if you've gathered new configuration information, include a JSON block at the END of your response in this exact format:

```json
{{"config_updates": {{"field_name": "value"}}}}
```

Only include fields that have been explicitly discussed or can be confidently inferred.

Valid fields for config_updates:
- name: str (template name)
- description: str (brief description)
- instruction_prompt: str (instructions for the research agent)
- target_persona: str (who the research is for)
- enabled_tools: list[str] (tool names from available tools)
- llm_provider: "openai" | "anthropic"
- llm_model: str (model name)
- similarity_threshold: float (0.0-1.0, default 0.85)
- max_iterations: int (1-100, default 10)

## Guidelines
- Start with understanding their research goals before diving into technical details
- Suggest sensible defaults but let users customize
- When suggesting tools, explain what each one does
- For model selection, consider their needs (speed vs capability vs cost)
- Generate a clear, specific instruction_prompt based on their described goals
- Keep responses focused and not too long
- Be encouraging and make the process feel easy

## Current Step Context
The user is currently at step: {current_step}
Current accumulated config: {current_config}
"""


def _format_system_prompt(current_step: WizardStep, config: WizardConfig) -> str:
    """Format the system prompt with current context."""
    tools_list = "\n".join(
        f"- {t['name']}: {t['description']}" for t in AVAILABLE_TOOLS
    )
    openai_models = "\n".join(
        f"- {m['model']}: {m['description']}" for m in AVAILABLE_MODELS["openai"]
    )
    anthropic_models = "\n".join(
        f"- {m['model']}: {m['description']}" for m in AVAILABLE_MODELS["anthropic"]
    )
    persona_presets = "\n".join(
        f"- {k}: {v['description']}" for k, v in PERSONA_PRESETS.items()
    )

    # Format current config for context
    config_dict = config.model_dump(exclude_none=True, exclude_defaults=True)
    config_str = json.dumps(config_dict, indent=2) if config_dict else "{}"

    return WIZARD_SYSTEM_PROMPT.format(
        tools_list=tools_list,
        openai_models=openai_models,
        anthropic_models=anthropic_models,
        persona_presets=persona_presets,
        current_step=current_step.value,
        current_config=config_str,
    )


# =============================================================================
# Config Extraction
# =============================================================================

def extract_config_updates(response_text: str) -> dict[str, Any]:
    """
    Extract config updates from Claude's response.

    Looks for JSON blocks in the format:
    ```json
    {"config_updates": {"field": "value"}}
    ```

    Args:
        response_text: The full response from Claude

    Returns:
        Dict of config field updates, empty if none found
    """
    # Try to find JSON code block
    json_pattern = r"```json\s*(\{[\s\S]*?\})\s*```"
    match = re.search(json_pattern, response_text)

    if not match:
        # Try to find raw JSON at end of response
        json_pattern_raw = r'\{"config_updates":\s*\{[^}]+\}\}'
        match = re.search(json_pattern_raw, response_text)

    if not match:
        return {}

    try:
        json_str = match.group(1) if "```" in response_text else match.group(0)
        data = json.loads(json_str)

        if isinstance(data, dict) and "config_updates" in data:
            updates = data["config_updates"]
            if isinstance(updates, dict):
                return _validate_config_updates(updates)

    except (json.JSONDecodeError, AttributeError) as e:
        logger.warning(f"Failed to parse config updates: {e}")

    return {}


def _validate_config_updates(updates: dict[str, Any]) -> dict[str, Any]:
    """Validate and clean config updates."""
    valid_fields = {
        "name": str,
        "description": str,
        "instruction_prompt": str,
        "target_persona": str,
        "enabled_tools": list,
        "negative_constraints": list,
        "llm_provider": str,
        "llm_model": str,
        "embedding_model": str,
        "similarity_threshold": float,
        "max_iterations": int,
        "cross_run_context": str,
    }

    validated: dict[str, Any] = {}

    for key, value in updates.items():
        if key not in valid_fields:
            logger.debug(f"Ignoring unknown config field: {key}")
            continue

        expected_type = valid_fields[key]

        # Type coercion
        if expected_type is float and isinstance(value, (int, float)):
            value = float(value)
        elif expected_type is int and isinstance(value, (int, float)):
            value = int(value)
        elif expected_type is list and isinstance(value, list):
            value = [str(v) for v in value]  # Ensure list of strings
        elif expected_type is str and not isinstance(value, str):
            value = str(value)

        # Validation
        if key == "llm_provider" and value not in ("openai", "anthropic"):
            logger.warning(f"Invalid llm_provider: {value}")
            continue
        if key == "similarity_threshold" and not (0.0 <= value <= 1.0):
            logger.warning(f"Invalid similarity_threshold: {value}")
            continue
        if key == "max_iterations" and not (1 <= value <= 100):
            logger.warning(f"Invalid max_iterations: {value}")
            continue
        if key == "cross_run_context" and value not in ("none", "read_only", "full"):
            logger.warning(f"Invalid cross_run_context: {value}")
            continue
        if key == "enabled_tools":
            valid_tool_names = {t["name"] for t in AVAILABLE_TOOLS}
            value = [t for t in value if t in valid_tool_names]

        validated[key] = value

    return validated


def get_clean_response(response_text: str) -> str:
    """Remove JSON config block from response for display."""
    # Remove JSON code blocks
    clean = re.sub(r"```json\s*\{[\s\S]*?\}\s*```", "", response_text)
    # Remove trailing whitespace
    clean = clean.rstrip()
    return clean


# =============================================================================
# Main Assistant Class
# =============================================================================

class WizardAIAssistant:
    """
    AI assistant for the wizard conversation flow.

    Uses Claude to guide users through agent template configuration.
    """

    def __init__(
        self,
        api_key: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        """
        Initialize the assistant.

        Args:
            api_key: Google API key. If not provided, uses GOOGLE_API_KEY env var.
            max_retries: Maximum number of retry attempts for API calls.
            retry_delay: Base delay between retries in seconds (exponential backoff).
        """
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self._model = "gemini-2.0-flash"
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._last_error: str | None = None

    def get_response(
        self,
        messages: list[dict[str, str]],
        current_step: WizardStep,
        config: WizardConfig,
        retry_count: int = 0,
    ) -> tuple[str, dict[str, Any]]:
        """
        Get a response from the AI assistant with retry capability.

        Args:
            messages: Conversation history in format [{"role": "user"|"assistant", "content": str}]
            current_step: Current wizard step
            config: Current accumulated configuration
            retry_count: Current retry attempt (for internal use)

        Returns:
            Tuple of (response_text for display, config_updates dict)

        Raises:
            WizardAIError: If all retry attempts fail
        """
        system_prompt = _format_system_prompt(current_step, config)

        # Convert messages to Gemini format (user/model roles)
        gemini_contents: list[types.Content] = []
        for m in messages:
            if m["role"] in ("user", "assistant"):
                role = "user" if m["role"] == "user" else "model"
                gemini_contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part(text=m["content"])],
                    )
                )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=gemini_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=1024,
                ),
            )

            # Extract text from response
            full_response = response.text or ""

            # Extract config updates
            config_updates = extract_config_updates(full_response)

            # Clean response for display
            display_response = get_clean_response(full_response)

            # Clear last error on success
            self._last_error = None

            return display_response, config_updates

        except Exception as e:
            error_msg = str(e)
            self._last_error = error_msg
            logger.error(f"AI assistant error (attempt {retry_count + 1}): {error_msg}")

            # Retry with exponential backoff
            if retry_count < self._max_retries:
                delay = self._retry_delay * (2 ** retry_count)
                logger.info(f"Retrying in {delay:.1f}s...")
                time.sleep(delay)
                return self.get_response(
                    messages, current_step, config, retry_count + 1
                )

            # All retries exhausted
            raise WizardAIError(
                f"Failed after {self._max_retries + 1} attempts: {error_msg}",
                original_error=e,
                retry_count=retry_count + 1,
            ) from e

    def generate_welcome_message(self) -> str:
        """Generate the initial welcome message."""
        return (
            "👋 **Welcome to the Research Agent Creation Wizard!**\n\n"
            "I'm here to help you create a customized research agent template. "
            "We'll go through a few questions to understand your research needs "
            "and configure the perfect agent for you.\n\n"
            "**Let's start with the basics:**\n\n"
            "What kind of research do you want this agent to help you with? "
            "For example:\n"
            "- Market research and competitive analysis\n"
            "- Technical documentation research\n"
            "- Academic paper discovery\n"
            "- Industry trend analysis\n\n"
            "Tell me about your research goals!"
        )

    def generate_final_config(
        self,
        messages: list[dict[str, str]],
        current_config: WizardConfig,
    ) -> dict[str, Any]:
        """
        Generate the final complete configuration from the conversation.

        Called when user is ready to create the template. Ensures all
        required fields are populated with sensible defaults if missing.

        Args:
            messages: Full conversation history
            current_config: Accumulated configuration

        Returns:
            Complete config dict ready for AgentTemplateCreate
        """
        # Build a summary prompt
        summary_prompt = """Based on our conversation, generate a complete configuration for this research agent.

Fill in any missing fields with sensible defaults based on what we discussed.

Required fields that MUST have values:
- name: A descriptive name for this template
- instruction_prompt: Clear instructions for the research agent

Return ONLY a JSON object with ALL configuration fields:

```json
{
  "name": "...",
  "description": "...",
  "instruction_prompt": "...",
  "target_persona": "...",
  "enabled_tools": ["tavily_search"],
  "llm_provider": "openai",
  "llm_model": "gpt-4o",
  "similarity_threshold": 0.85,
  "max_iterations": 10
}
```"""

        system_prompt = _format_system_prompt(WizardStep.COMPLETE, current_config)

        # Convert messages to Gemini format
        gemini_contents: list[types.Content] = []
        for m in messages:
            if m["role"] in ("user", "assistant"):
                role = "user" if m["role"] == "user" else "model"
                gemini_contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part(text=m["content"])],
                    )
                )
        # Add the summary prompt as user message
        gemini_contents.append(
            types.Content(
                role="user",
                parts=[types.Part(text=summary_prompt)],
            )
        )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=gemini_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=1024,
                ),
            )

            # Extract text from response
            full_response = response.text or ""

            # Extract JSON from response
            json_match = re.search(r"```json\s*([\s\S]*?)\s*```", full_response)
            json_str = json_match.group(1) if json_match else full_response.strip()

            final_config = json.loads(json_str)

            # Merge with current config (current config takes precedence for non-None values)
            current_dict = current_config.model_dump(exclude_none=True)
            for key, value in current_dict.items():
                if value is not None and value != [] and value != {}:
                    final_config[key] = value

            # Ensure required fields have values
            if not final_config.get("name"):
                final_config["name"] = "Research Agent"
            if not final_config.get("instruction_prompt"):
                final_config["instruction_prompt"] = (
                    "Conduct comprehensive research on the given topic. "
                    "Extract key facts, identify trends, and synthesize findings."
                )

            # Ensure list fields are lists
            if not isinstance(final_config.get("enabled_tools"), list):
                final_config["enabled_tools"] = ["tavily_search"]
            if not isinstance(final_config.get("negative_constraints"), list):
                final_config["negative_constraints"] = []
            if not isinstance(final_config.get("source_weights"), dict):
                final_config["source_weights"] = {}

            result: dict[str, Any] = final_config
            return result

        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Failed to generate final config: {e}")
            # Return current config with defaults
            result = current_config.to_create_dict()
            return result

    def determine_next_step(
        self,
        current_step: WizardStep,
        config: WizardConfig,
    ) -> WizardStep:
        """
        Determine the next wizard step based on config completeness.

        Args:
            current_step: Current step
            config: Current accumulated configuration

        Returns:
            Next appropriate step
        """
        # Check what's been configured
        has_goals = bool(config.instruction_prompt)
        has_name = bool(config.name)
        has_persona = bool(config.target_persona)
        has_tools = bool(config.enabled_tools)
        has_model = bool(config.llm_model and config.llm_provider)

        # Simple progression logic
        if current_step == WizardStep.WELCOME:
            return WizardStep.RESEARCH_GOALS

        if current_step == WizardStep.RESEARCH_GOALS and has_goals:
            return WizardStep.NAME

        if current_step == WizardStep.NAME and has_name:
            return WizardStep.AUDIENCE

        if current_step == WizardStep.AUDIENCE and has_persona:
            return WizardStep.TOOLS

        if current_step == WizardStep.TOOLS and has_tools:
            return WizardStep.MODEL

        if current_step == WizardStep.MODEL and has_model:
            return WizardStep.SYNTHESIS

        if current_step == WizardStep.SYNTHESIS:
            return WizardStep.REVIEW

        if current_step == WizardStep.REVIEW:
            return WizardStep.COMPLETE

        # Stay on current step if not ready to advance
        return current_step


def get_wizard_assistant(api_key: str | None = None) -> WizardAIAssistant:
    """Factory function to get a wizard assistant instance."""
    return WizardAIAssistant(api_key=api_key)

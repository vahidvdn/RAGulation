"""Test-wide setup."""

import os

# Unit tests never send traces to LangSmith, even if a developer's shell or
# `.env` turns tracing on. `load_dotenv` (in the CLI) doesn't override this.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"  # the older name for the same switch

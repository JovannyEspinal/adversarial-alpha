import yaml
import os
from dotenv import load_dotenv
from llama_index.core import Settings

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
config_path = os.path.join(PROJECT_ROOT, "config.yaml")

with open(config_path) as f:
    config = yaml.safe_load(f)

config["edgar"]["user_agent"] = os.getenv("EDGAR_USER_AGENT")
config["paths"]["cik_mapping"] = os.path.join(PROJECT_ROOT, config["paths"]["cik_mapping"])
config["paths"]["cached_filings"] = os.path.join(PROJECT_ROOT, config["paths"]["cached_filings"])
config["paths"]["chroma_db"] = os.path.join(PROJECT_ROOT, config["paths"]["chroma_db"])

edgar_config = config["edgar"]
edgar_user_agent_headers = {"User-Agent": edgar_config["user_agent"]}

models_config = config["models"]

Settings.chunk_size = config["indexing"]["chunk_size"]
Settings.chunk_overlap = config["indexing"]["chunk_overlap"]
#!/usr/bin/env python3
"""
Scrape the most recent 20 posts from EA Forum and process them for analysis.

This script fetches the latest posts from the EA Forum via GraphQL, performs 
analysis (summarization, implication identification, clustering/tagging) using 
the Gemini API, generates embeddings using OpenAI, calculates additional metadata 
(word count, reading time, links), and inserts the processed data into a PostgreSQL 
database, handling potential duplicates based on normalized titles.
"""

# ================================================================
#                            Imports
# ================================================================
import os
import re
import json
import time
import logging
from datetime import datetime, timezone, date # Explicit imports for clarity
import sys # For exiting early
import uuid # For generating UUIDs
from collections import defaultdict # For time-series processing

import requests
from markdownify import markdownify
from bs4 import BeautifulSoup
import psycopg2
from psycopg2 import extras # Explicit import for batch insertion
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv
from google import genai as genai
from google.genai import types # Explicit import for types
from openai import OpenAI
from openai import APIError, RateLimitError

# ================================================================
#                      Environment & Setup
# ================================================================
load_dotenv()  # Load .env BEFORE using env vars

# --- Essential Environment Variables ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
DATABASE_URL   = os.environ.get("AI_SAFETY_FEED_DB_URL")
OPENAI_API_KEY = os.environ.get("OPEN_AI_FREE_CREDITS_KEY")

# --- Rate Limiting Globals ---
_request_count = 0
_last_long_pause = time.time()

# --- Statistics Tracking ---
_stats = {
    'posts_saved': 0,
    'comments_saved': 0,
    'posts_failed': 0,
    'comments_failed': 0,
    'queries_failed': 0,
    'queries_retried': 0
}

# --- Initial Checks ---
if not GEMINI_API_KEY:
    print("CRITICAL ERROR: GEMINI_API_KEY environment variable not set. Cannot perform analysis.")
    sys.exit(1)

if not DATABASE_URL:
    print("CRITICAL ERROR: AI_SAFETY_FEED_DB_URL environment variable not set. Cannot connect to database.")
    sys.exit(1)

if not OPENAI_API_KEY:
    print("CRITICAL ERROR: OPENAI_API_KEY environment variable not set. Cannot generate embeddings.")
    logging.critical("CRITICAL ERROR: OPENAI_API_KEY environment variable not set. Cannot generate embeddings.")
    sys.exit(1)

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logging.getLogger("google.generativeai").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# ================================================================
#                     Forum‑specific constants
# ================================================================
EA_API_URL = "https://forum.effectivealtruism.org/graphql"



DEFAULT_LIMIT = 5000
BATCH_SIZE    = 1

# Control flags
DEBUG_MODE = False  # Set to False when ready to save to DB
TARGET_TABLE = "fellowship_mvp"  # New table name

CUTOFF_DATE = datetime(2025, 1, 1, tzinfo=timezone.utc) # Only posts from Jan 1, 2025 and later

# ================================================================
#                 Filtering Thresholds & Tag Sets
# ================================================================
# Basic filtering criteria
# Now just filtering out April Fools posts and old posts

APRIL_FOOLS_TAGS = {"April Fool's", "April Fools' Day"}

# ================================================================
#                      Database Configuration
# ================================================================
DB_COLS = (
    "post_id", "title", "title_normalized", "page_url",
    "html_body", "base_score", "comment_count",
    "posted_at", "created_at",
    "author_id", "author_display_name", "coauthor_ids", "coauthor_names",
    "tag_ids", "tag_names",
    "markdown_content", "word_count", "reading_time_minutes", "external_links",
    "short_summary", "long_summary",
    "title_embedding", "content_embedding",
    "source_type", "processing_version", "processing_errors"
)
NUM_DB_COLS = len(DB_COLS)

INSERT_SQL = f"""
INSERT INTO {TARGET_TABLE} ({', '.join(DB_COLS)})
VALUES ({', '.join(['%s'] * NUM_DB_COLS)})
ON CONFLICT (title_normalized) DO NOTHING;
"""

SKIP_INSERT_SQL = f"""
INSERT INTO {TARGET_TABLE}_skipped (post_id, title_normalized, page_url, skip_reason)
VALUES (%s, %s, %s, %s)
ON CONFLICT (title_normalized) DO NOTHING;
"""

# Comments table configuration
COMMENTS_TABLE = f"{TARGET_TABLE}_comments"
COMMENT_COLS = (
    "comment_id", "post_id", "parent_comment_id",
    "html_body", "markdown_content",
    "base_score", "word_count", 
    "author_id", "author_display_name", "author_slug",
    "posted_at", "created_at",
    "source_type", "processing_version", "processing_errors"
)
NUM_COMMENT_COLS = len(COMMENT_COLS)

COMMENT_INSERT_SQL = f"""
INSERT INTO {COMMENTS_TABLE} ({', '.join(COMMENT_COLS)})
VALUES ({', '.join(['%s'] * NUM_COMMENT_COLS)})
ON CONFLICT (comment_id) DO NOTHING;
"""

def record_skip(cur, post_id: str, title_norm: str, source_url: str | None, skip_reason: str = "Processing error"):
    cur.execute(SKIP_INSERT_SQL, (
        str(post_id) if post_id is not None else 'N/A',
        str(title_norm),
        str(source_url) if source_url is not None else None,
        skip_reason
    ))

# ================================================================
#                          Gemini Helpers
# ================================================================

def _rate_limit_pause():
    """Handle rate limiting with 3s between requests and 30s every 20 requests."""
    global _request_count, _last_long_pause
    
    _request_count += 1
    
    # Every 20 requests, pause for 30 seconds
    if _request_count % 20 == 0:
        logging.info(f"Request #{_request_count}: Pausing 30 seconds for rate limiting...")
        time.sleep(30)
        _last_long_pause = time.time()
    else:
        # Regular 3-second pause between requests
        time.sleep(3)

def _print_stats():
    """Print current statistics."""
    print(f"\n=== STATISTICS ===")
    print(f"Posts saved: {_stats['posts_saved']}")
    print(f"Comments saved: {_stats['comments_saved']}")
    print(f"Posts failed: {_stats['posts_failed']}")
    print(f"Comments failed: {_stats['comments_failed']}")
    print(f"Queries failed: {_stats['queries_failed']}")
    print(f"Queries retried: {_stats['queries_retried']}")
    print(f"==================\n")

def call_gemini_api(prompt: str, model_name: str = "gemini-2.5-flash") -> str: # Use stable model
    if not GEMINI_API_KEY:
        logging.warning("call_gemini_api called without GEMINI_API_KEY.")
        return "Analysis skipped (missing API key)."

    _rate_limit_pause()
    logging.debug(f"Calling Gemini API (model: {model_name}) with prompt (first 100 chars): {prompt[:100]}...")
    try:
        # Use the working client-based approach from the old script
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2)
        )

        if hasattr(response, 'text'):
            result = response.text.strip()
        elif hasattr(response, 'parts') and response.parts:
            result = "".join(part.text for part in response.parts).strip()
        else:
            logging.warning(f"Gemini API response structure was unexpected: {response}")
            result = "Error: Could not extract text from API response."

        if not result:
             logging.warning(f"Gemini API returned an empty result for prompt: {prompt[:100]}...")
             result = "Error: Analysis returned empty result."
        elif result.startswith("Error:"):
             logging.warning(f"Gemini API returned an error message: '{result}'")

        logging.debug(f"Gemini API call successful. Result (first 100 chars): {result[:100]}...")
        return result

    except Exception as e:
        logging.error(f"Unexpected error during Gemini API call: {e}", exc_info=True)
        return f"Error: {e}"
    except Exception as e:
        logging.error(f"Unexpected error during Gemini API call: {e}", exc_info=True)
        return f"Error during analysis: {e}"

def generate_short_summary(text_to_summarize: str) -> str: # Renamed from summarize_text
    if not text_to_summarize or text_to_summarize.isspace():
        logging.info("Skipping short summary: Input content was empty.")
        return "Content was empty."
    prompt = f"""
Summarize the following AI safety content in 1-2 concise sentences (maximum 50 words).
Focus on the core argument, key insight, or main conclusion.
Use clear, accessible language.
The summary should help readers quickly understand what makes this content valuable.

--- Content to summarize ---
{text_to_summarize}
"""
    return call_gemini_api(prompt)

def generate_long_summary(text_to_summarize: str) -> str: # Renamed from generate_paragraph_summary
    if not text_to_summarize or text_to_summarize.isspace():
        logging.info("Skipping long summary: Input content was empty.")
        return "Content was empty."
    prompt = f"""
Generate a structured summary of the following AI safety content. The summary should consist of:

1.  A brief 1-sentence introduction highlighting the main point.
2.  3-5 bullet points covering key arguments, evidence, or insights. Format EACH bullet point as:
    *   **Key concept**: Explanation.
3.  A brief 1-sentence conclusion with the author's final thoughts.

--- Rules ---
-   Make each bullet point concise.
-   Bold only the key concept at the start of each bullet.
-   Use markdown for bullet points.
-   Include a double line break after the introduction and before the conclusion.
-   Output only the summary.

--- Content to summarize ---
{text_to_summarize}
"""
    return call_gemini_api(prompt)



    prompt = f"""
You are the "AI-Safety-Tagger"—an expert taxonomist for an AI-safety news feed.

---  TASK  ---
Given one blog-style post, do BOTH of the following:

1. **Pick exactly one "Cluster"** that best captures the *main theme*
   (see the list of Clusters below).

2. **Choose 1 to 4 "Canonical Tags"** from the same list that most precisely
   describe the post.
   • Tags *must* come from the taxonomy.
   • Prefer the most specific tags.
   • A tag may be selected even if it appears only in the "Synonyms"
     column—use its Canonical form in your answer.

Return your answer as valid JSON, with this schema:

{{
  "cluster": "<one Cluster name>",
  "tags": ["<Canonical tag 1>", "... up to 4"]
}}

Do not output anything else.

--- INPUT ---
Title: {title}
Original author-supplied tags: {tags_list}
Markdown body:
{content_markdown}

--- TAXONOMY ---
[... Same taxonomy as before ...]
• Core AI Safety & Alignment
- AI alignment (Human alignment)
- Existential risk (X-risk)
- Threat models (AI) (AI threat models)
- Interpretability (Interpretability (ML & AI); Transparency)
- Inner alignment
- Outer alignment
- Deceptive alignment
- Eliciting latent knowledge (ELK)
- Robustness (Adversarial robustness)
- Alignment field-building (AI alignment field-building)
- Value learning (Preference learning; Alignment via human values)

• AI Governance & Policy
- AI governance (GovAI)
- Compute governance (GPU export controls; Chip governance)
- AI regulation (Regulation)
- Standards & auditing (Safety standards; Red-teaming)
- Responsible scaling (Scaling policies; RSF)
- International coordination (Geopolitics)
- Slowing down AI (Slow takeoff; Pause AI)
- Open-source models (Open-source LLMs)
- Policy (Public policy (generic))
- Compute controls (Hardware throttling)

• Technical ML Safety
- Reinforcement learning (RL)
- Human feedback (RLHF; RLAIF)
- Model editing (Model surgery)
- Scalable oversight (Debate; Tree-of-thought)
- CoT alignment (CoT alignment)
- Scaling laws
- Benchmarks & evals
- Mechanistic interpretability
- Value decomposition (Shard theory)

• Forecasting & World Modeling
- World modeling
- Forecasting (Quantitative forecasting)
- Prediction markets

• Biorisk & Other GCRs
- Biorisk (Biosecurity; Pandemic preparedness)
- Nuclear risk (Nuclear war; Nuclear winter)
- Global catastrophic risk (GCR)

• Effective Altruism & Meta
- Cause prioritization
- Effective giving
- Career choice (Career planning)
- Community building (Building effective altruism)
- Field-building (AI)
- Epistemics & rationality (Rationality)

• Philosophy & Foundations
- Decision theory (CDT; EDT; UDT)
- Moral uncertainty
- Population ethics
- Agent foundations (Agent foundations research)
- Value drift
- Info hazards (Information hazards)

• Org-specific updates
- Anthropic
- OpenAI
- DeepMind
- Meta
- ARC (Alignment Research Center)
---
Remember: return only JSON with "cluster" and "tags".
"""
    raw_response = call_gemini_api(prompt)

    if raw_response.startswith("Error:") or raw_response.startswith("Analysis skipped"):
        return {"error": raw_response}

    cleaned_response = raw_response.strip()
    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response[len("```json"):].strip()
    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-len("```")].strip()

    try:
        parsed_json = json.loads(cleaned_response)
        if isinstance(parsed_json, dict) and \
           "cluster" in parsed_json and isinstance(parsed_json["cluster"], str) and \
           "tags" in parsed_json and isinstance(parsed_json["tags"], list) and \
           all(isinstance(tag, str) for tag in parsed_json["tags"]):
            
            cleaned_cluster = remove_parentheses_content(parsed_json["cluster"])
            cleaned_tags = [remove_parentheses_content(tag) for tag in parsed_json["tags"]]
            
            return {"cluster": cleaned_cluster, "tags": cleaned_tags}
        else:
            logging.warning(f"Parsed JSON from cluster/tag API has unexpected structure/types: {parsed_json}")
            return {"error": "Parsed JSON has unexpected structure or types"}
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON from cluster/tag API. Error: {e}. Response: '{cleaned_response}'")
        return {"error": f"Failed to parse JSON response: {e}"}
    except Exception as e:
        logging.error(f"Unexpected error processing cluster/tag API response: {e}", exc_info=True)
        return {"error": f"Unexpected error processing cluster/tag response: {e}"}

# ================================================================
#                     OpenAI Embedding Helper
# ================================================================

def generate_embeddings(openai_client, short_text: str, full_text: str, model="text-embedding-3-small") -> tuple[list[float] | None, list[float] | None]:
    if not openai_client:
        logging.warning("OpenAI client not initialized. Skipping embedding generation.")
        return None, None

    short_text = short_text or ""
    full_text = full_text or ""

    if not short_text.strip() and not full_text.strip():
        logging.debug("Skipping embedding generation: Both short and full texts are empty.")
        return None, None
    
    inputs_to_embed = []
    if short_text.strip():
        inputs_to_embed.append(short_text)
    else: # Need to send a placeholder if short_text is empty to maintain response structure
        inputs_to_embed.append("placeholder_for_empty_short_text") 
        
    if full_text.strip():
        inputs_to_embed.append(full_text)
    else: # Placeholder for empty full_text
        inputs_to_embed.append("placeholder_for_empty_full_text")

    try:
        _rate_limit_pause()
        logging.debug(f"  -> Generating OpenAI embeddings for {len(inputs_to_embed)} input(s) using model '{model}'...")
        response = openai_client.embeddings.create(
            model=model,
            input=inputs_to_embed
        )
        
        embedding_short = None
        embedding_full = None

        if len(response.data) == 2:
            if short_text.strip(): # Only assign if original text was not empty
                embedding_short = response.data[0].embedding
            if full_text.strip(): # Only assign if original text was not empty
                embedding_full = response.data[1].embedding
            
            logging.debug(f"  -> OpenAI embeddings generated. Short: {'Yes' if embedding_short else 'No'}, Full: {'Yes' if embedding_full else 'No'}")
            return embedding_short, embedding_full
        else:
            logging.warning(f"Unexpected number of embeddings received: {len(response.data)}")
            return None, None
            
    except (APIError, RateLimitError) as e:
        logging.error(f"OpenAI API error during embedding generation: {e}")
        return None, None
    except Exception as e:
        logging.error(f"Unexpected error during OpenAI embedding generation: {e}", exc_info=True)
        return None, None

# ================================================================
#                         Utility Helpers
# ================================================================
def generate_uuid_str() -> str:
    """Generates a new UUID and returns it as a string."""
    return str(uuid.uuid4())

def remove_parentheses_content(text: str) -> str:
    if not text: return text
    cleaned = re.sub(r'\([^)]*\)', '', text)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def normalise_title(title: str) -> str:
    """
    Normalizes a title: lowercase, removes non-alphanumeric (keeps spaces),
    replaces multiple spaces with one, strips.
    """
    if not title: return ""
    # Convert to lowercase
    title = title.lower()
    # Remove characters that are not letters, numbers, or whitespace
    title = re.sub(r'[^a-z0-9\s]+', '', title)
    # Replace multiple whitespace characters with a single space
    title = re.sub(r"\s+", " ", title).strip()
    return title

def iso_to_dt(iso_string: str | None) -> datetime | None:
    if not iso_string: return None
    try:
        dt_obj = datetime.fromisoformat(iso_string.replace('Z', '+00:00'))
        return dt_obj.astimezone(timezone.utc) if dt_obj.tzinfo else dt_obj.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError) as e:
        logging.warning(f"Could not parse ISO date string: '{iso_string}'. Error: {e}")
        return None

def safe_int_or_none(value: any) -> int | None: # Modified to return None
    if value is None: return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None

def calculate_word_count_and_reading_time(markdown_text: str | None) -> tuple[int | None, int | None]:
    """Calculates word count and estimated reading time (words/200)."""
    if not markdown_text or markdown_text.isspace():
        return None, None
    
    # Basic word count: split by whitespace
    words = markdown_text.split()
    word_count = len(words)
    
    if word_count == 0:
        return 0, 0
        
    # Average reading speed: 200 words per minute
    reading_time_minutes = round(word_count / 200)
    if reading_time_minutes == 0 and word_count > 0 : # Ensure at least 1 min for very short texts with content
        reading_time_minutes = 1

    return word_count, reading_time_minutes

def extract_external_links(html_content: str | None) -> list[str] | None:
    """Extracts all unique external links (href) from HTML content."""
    if not html_content:
        return None
    
    links = set()
    try:
        soup = BeautifulSoup(html_content, 'html.parser')
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            # Basic check for external links (starts with http/https)
            if href and (href.startswith('http://') or href.startswith('https://')):
                links.add(href)
    except Exception as e:
        logging.warning(f"Failed to parse HTML for link extraction: {e}")
        return None # Or empty list: []
        
    return sorted(list(links)) if links else None


# ================================================================
#                      GraphQL Fetching Logic
# ================================================================
POST_FIELDS = """
  _id
  title
  slug
  pageUrl
  htmlBody
  baseScore
  commentCount
  postedAt
  createdAt
  tags {
    _id
    name
  }
  user {
    _id
    displayName
  }
  coauthors {
    _id
    displayName
  }
"""

def get_forum_posts_by_date_range(api_url: str, after_date: str, before_date: str, limit: int = 500) -> list[dict]:
    """Fetch posts from EA Forum within a specific date range."""
    source_desc = f"{api_url} ({after_date} to {before_date})"
    
    query = f"""
    {{
      posts(
        input: {{
          terms: {{
            view: "new"
            limit: {limit}
            after: "{after_date}"
            before: "{before_date}"
          }}
        }}
      ) {{
        results {{
          {POST_FIELDS}
        }}
      }}
    }}
    """
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "AI-Safety-Feed-Ingestion-Script/1.2"
    }

    print(f"Executing GraphQL query for posts from {source_desc}...")
    logging.info(f"Executing GraphQL query for posts from {source_desc}")

    try:
        for attempt in range(2):  # Two attempts: original + 1 retry
            try:
                _rate_limit_pause()
                response = requests.post(api_url, json={"query": query}, headers=headers, timeout=90)
                response.raise_for_status()
                result = response.json()
                break  # Success, exit retry loop
            except (requests.exceptions.RequestException, Exception) as e:
                if attempt == 0:  # First attempt failed, retry
                    _stats['queries_retried'] += 1
                    logging.warning(f"Query attempt 1 failed, retrying: {e}")
                    time.sleep(5)  # Brief pause before retry
                    continue
                else:  # Second attempt failed
                    _stats['queries_failed'] += 1
                    raise  # Re-raise the exception

        if "errors" in result:
            logging.error(f"GraphQL API ({source_desc}) returned errors: {json.dumps(result['errors'], indent=2)}")
            print(f"ERROR: GraphQL API ({source_desc}) returned errors. Check logs.")
            return []

        if "data" not in result or "posts" not in result["data"] or "results" not in result["data"]["posts"]:
             logging.warning(f"Unexpected response structure from {source_desc}. 'data.posts.results' not found.")
             print(f"WARNING: Unexpected response structure from {source_desc}. Check logs.")
             return []

        posts_data = result["data"]["posts"]["results"]
        print(f"Successfully fetched {len(posts_data)} posts from {source_desc}.")
        logging.info(f"Successfully fetched {len(posts_data)} posts from {source_desc}.")
        return posts_data

    except requests.exceptions.HTTPError as http_err:
        logging.error(f"Query failed for {source_desc} with HTTPError: {http_err}", exc_info=True)
        logging.error(f"Failed GraphQL Query was:\n{query}")
        if http_err.response is not None:
            logging.error(f"Response content from server: {http_err.response.text}")
        print(f"ERROR: Query failed for {source_desc}: {http_err}. Check logs for query and response.")
        return []
    except requests.exceptions.Timeout:
        logging.error(f"Query timed out for {source_desc}.")
        print(f"ERROR: Query failed for {source_desc}: Request timed out.")
        return []
    except requests.exceptions.RequestException as e:
        logging.error(f"Query failed for {source_desc}: {e}", exc_info=True)
        print(f"ERROR: Query failed for {source_desc}: {e}")
        return []
    except json.JSONDecodeError as e:
        logging.error(f"Failed to decode JSON from {source_desc}: {e}")
        print(f"ERROR: Failed to decode JSON response from {source_desc}. Check logs.")
        return []
    except Exception as e:
        logging.error(f"Unexpected error fetching posts from {source_desc}: {e}", exc_info=True)
        print(f"ERROR: An unexpected error occurred fetching posts from {source_desc}. Check logs.")
        return []


def get_forum_posts(api_url: str, tag_id: str | None = None, limit: int = DEFAULT_LIMIT) -> list[dict]:
    if tag_id:
        view_clause = f'view: "tagById", tagId: "{tag_id}"'
        source_desc = f"{api_url} (Tag ID: {tag_id})"
    else:
        view_clause = 'view: "new"'
        source_desc = f"{api_url} (View: new)"

    query = f"""
    {{
      posts(
        input: {{
          terms: {{
            {view_clause}
            limit: {limit}
          }}
        }}
      ) {{
        results {{
          {POST_FIELDS}
        }}
      }}
    }}
    """
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "AI-Safety-Feed-Ingestion-Script/1.2" # Incremented version
    }

    print(f"Executing GraphQL query for {limit} posts from {source_desc}...")
    logging.info(f"Executing GraphQL query for {limit} posts from {source_desc}")

    try:
        for attempt in range(2):  # Two attempts: original + 1 retry
            try:
                _rate_limit_pause()
                response = requests.post(api_url, json={"query": query}, headers=headers, timeout=90)
                response.raise_for_status() # This is where the HTTPError was raised
                result = response.json()
                break  # Success, exit retry loop
            except (requests.exceptions.RequestException, Exception) as e:
                if attempt == 0:  # First attempt failed, retry
                    _stats['queries_retried'] += 1
                    logging.warning(f"Query attempt 1 failed, retrying: {e}")
                    time.sleep(5)  # Brief pause before retry
                    continue
                else:  # Second attempt failed
                    _stats['queries_failed'] += 1
                    raise  # Re-raise the exception

        if "errors" in result:
            # Log GraphQL-specific errors if the HTTP request was successful but the query failed
            logging.error(f"GraphQL API ({source_desc}) returned errors: {json.dumps(result['errors'], indent=2)}")
            print(f"ERROR: GraphQL API ({source_desc}) returned errors. Check logs. Query: {query}") # Print query for debug
            return []

        if "data" not in result or "posts" not in result["data"] or "results" not in result["data"]["posts"]:
             logging.warning(f"Unexpected response structure from {source_desc}. 'data.posts.results' not found.")
             print(f"WARNING: Unexpected response structure from {source_desc}. Check logs.")
             return []

        posts_data = result["data"]["posts"]["results"]
        print(f"Successfully fetched {len(posts_data)} posts from {source_desc}.")
        logging.info(f"Successfully fetched {len(posts_data)} posts from {source_desc}.")
        return posts_data

    except requests.exceptions.HTTPError as http_err: # Catch HTTPError specifically
        logging.error(f"Query failed for {source_desc} with HTTPError: {http_err}", exc_info=True)
        logging.error(f"Failed GraphQL Query was:\n{query}") # Log the query that failed
        if http_err.response is not None:
            logging.error(f"Response content from server: {http_err.response.text}")
        print(f"ERROR: Query failed for {source_desc}: {http_err}. Check logs for query and response.")
        return []
    except requests.exceptions.Timeout:
        logging.error(f"Query timed out for {source_desc}.")
        print(f"ERROR: Query failed for {source_desc}: Request timed out.")
        return []
    except requests.exceptions.RequestException as e:
        logging.error(f"Query failed for {source_desc}: {e}", exc_info=True)
        print(f"ERROR: Query failed for {source_desc}: {e}")
        return []
    except json.JSONDecodeError as e: # If response is not JSON despite 200 OK (unlikely here after raise_for_status)
        logging.error(f"Failed to decode JSON from {source_desc}: {e}")
        print(f"ERROR: Failed to decode JSON response from {source_desc}. Check logs.")
        return []
    except Exception as e:
        logging.error(f"Unexpected error fetching posts from {source_desc}: {e}", exc_info=True)
        print(f"ERROR: An unexpected error occurred fetching posts from {source_desc}. Check logs.")
        return []

# ================================================================
#                  Comment Processing Logic
# ================================================================

def get_all_comments_for_post(api_url: str, post_id: str) -> list[dict]:
    """
    Fetches all comments for a given post ID.
    Note: EA Forum GraphQL API has a bug where postId filter is ignored.
    We need to fetch all comments and filter client-side.
    """
    print(f"    - Fetching comments for post {post_id}...")
    
    # Query includes post info so we can filter client-side
    query = f"""
    query GetPostComments {{
      comments(input: {{
        terms: {{
          view: "postCommentsTop",
          postId: "{post_id}",
          limit: 100
        }}
      }}) {{
        results {{
          _id
          baseScore
          user {{
            displayName
            slug
          }}
          htmlBody
          postedAt
          parentCommentId
          post {{
            _id
            title
          }}
        }}
      }}
    }}
    """
    
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "AI-Safety-Feed-Ingestion-Script/1.4"
    }

    try:
        for attempt in range(2):  # Two attempts: original + 1 retry
            try:
                _rate_limit_pause()
                response = requests.post(api_url, json={"query": query}, headers=headers, timeout=120)
                response.raise_for_status()
                data = response.json()
                break  # Success, exit retry loop
            except (requests.exceptions.RequestException, Exception) as e:
                if attempt == 0:  # First attempt failed, retry
                    _stats['queries_retried'] += 1
                    logging.warning(f"Comment query attempt 1 failed, retrying: {e}")
                    time.sleep(5)  # Brief pause before retry
                    continue
                else:  # Second attempt failed
                    _stats['queries_failed'] += 1
                    raise  # Re-raise the exception

        if "errors" in data:
            logging.warning(f"GraphQL error fetching comments for post {post_id}: {data['errors']}")
            print(f"    - GraphQL error: {data['errors']}")
            return []

        all_results = data.get("data", {}).get("comments", {}).get("results", [])
        print(f"    - Retrieved {len(all_results)} total comments from API")
        
        # CLIENT-SIDE FILTERING: EA Forum API ignores postId filter!
        filtered_results = []
        for comment in all_results:
            comment_post = comment.get("post", {})
            if comment_post and comment_post.get("_id") == post_id:
                filtered_results.append(comment)
        
        print(f"    - Filtered to {len(filtered_results)} comments actually for this post")
        return filtered_results

    except requests.exceptions.Timeout as e:
        print(f"    - Request timed out after 60s: {e}")
        logging.error(f"Timeout fetching comments for post {post_id}: {e}")
        return []
    except requests.exceptions.RequestException as e:
        print(f"    - HTTP error: {e}")
        logging.error(f"HTTP error fetching comments for post {post_id}: {e}")
        return []
    except json.JSONDecodeError as e:
        print(f"    - JSON decode error: {e}")
        logging.error(f"JSON decode error fetching comments for post {post_id}: {e}")
        return []
    except Exception as e:
        print(f"    - Unexpected error: {e}")
        logging.error(f"Unexpected error fetching comments for post {post_id}: {e}")
        return []

def process_comment_for_db(comment: dict, post_id: str) -> tuple:
    """
    Processes a single comment and returns a tuple ready for database insertion.
    
    Returns: tuple matching COMMENT_COLS
    """
    comment_id = comment.get("_id")
    parent_comment_id = comment.get("parentCommentId")
    html_body = comment.get("htmlBody", "")
    
    # Convert HTML to markdown
    markdown_content = None
    if html_body:
        try:
            markdown_content = markdownify(html_body, heading_style="ATX", bullets="-")
        except Exception as e:
            logging.warning(f"Failed to convert comment HTML to markdown: {e}")
            markdown_content = html_body  # Fallback to HTML
    
    # Calculate word count
    word_count = None
    if markdown_content:
        words = markdown_content.split()
        word_count = len(words)
    
    base_score = safe_int_or_none(comment.get("baseScore"))
    posted_at = iso_to_dt(comment.get("postedAt"))
    
    # Author information
    author_id = None
    author_display_name = None
    author_slug = None
    if comment.get("user"):
        user = comment["user"]
        author_id = user.get("_id")
        author_display_name = user.get("displayName")
        author_slug = user.get("slug")
    
    return (
        comment_id,                          # comment_id
        post_id,                            # post_id
        parent_comment_id,                  # parent_comment_id
        html_body,                          # html_body
        markdown_content,                   # markdown_content
        base_score,                         # base_score
        word_count,                         # word_count
        author_id,                          # author_id
        author_display_name,                # author_display_name
        author_slug,                        # author_slug
        posted_at,                          # posted_at
        datetime.now(timezone.utc),         # created_at
        "EA Forum",                         # source_type
        "1.0",                             # processing_version
        None                               # processing_errors
    )

# ================================================================
#                     Source‑Specific Filtering
# ================================================================
# (Filtering logic remains largely the same, as it's pre-DB schema changes)

def filter_ea_posts(posts: list[dict]) -> list[dict]:
    print(f"\n--- Processing {len(posts)} EA Forum posts ---")
    if not posts: return []
    filtered_posts = []
    for p in posts:
        if not p or not p.get('pageUrl') or not p.get('postedAt'): continue
        posted_at_dt = iso_to_dt(p.get("postedAt"))
        if not posted_at_dt or posted_at_dt < CUTOFF_DATE: continue
        post_tags = p.get("tags", [])
        has_april_fools_tag = any(t and t.get("name") in APRIL_FOOLS_TAGS for t in post_tags)
        if has_april_fools_tag: continue
        p["source_type"] = "EA Forum"
        filtered_posts.append(p)
    print(f"--- Found {len(filtered_posts)} EA Forum posts meeting criteria ---")
    return filtered_posts



# ================================================================
#                     Deduplication Helper
# ================================================================
def choose_highest_score(posts: list[dict]) -> list[dict]:
    print(f"\n--- Deduplicating {len(posts)} posts by normalized title (keeping highest score) ---")
    posts_by_norm_title: dict[str, dict] = {}
    discarded_no_title = 0
    valid_post_count = 0

    for p in posts:
        title = p.get("title")
        if not title:
            discarded_no_title += 1
            continue
        valid_post_count +=1
        norm_title = normalise_title(title)
        current_score = safe_int_or_none(p.get("baseScore")) or -float('inf') # Handle None for comparison

        existing_post = posts_by_norm_title.get(norm_title)
        if existing_post is None or current_score > (safe_int_or_none(existing_post.get("baseScore")) or -float('inf')):
            posts_by_norm_title[norm_title] = p
    
    unique_posts = list(posts_by_norm_title.values())
    duplicates_removed = valid_post_count - len(unique_posts)
    if discarded_no_title > 0:
        print(f"--- Discarded {discarded_no_title} posts lacking a title ---")
    print(f"--- Kept {len(unique_posts)} unique posts (removed {duplicates_removed} lower-scoring duplicates) ---")
    return unique_posts

def generate_monthly_date_ranges(start_year: int = 2025, start_month: int = 1, end_month: int = 8) -> list[tuple[str, str]]:
    """Generate monthly date ranges from Jan 2025 to Aug 2025."""
    date_ranges = []
    
    for month in range(start_month, end_month + 1):
        # First day of the month
        after_date = f"{start_year}-{month:02d}-01"
        
        # First day of next month (or Sept 1 for August)
        if month == 12:
            before_date = f"{start_year + 1}-01-01"
        else:
            before_date = f"{start_year}-{month + 1:02d}-01"
        
        date_ranges.append((after_date, before_date))
    
    return date_ranges

# ================================================================
#                     Main Processing Logic
# ================================================================
def main():
    start_time = time.time()
    print(f"Starting EA Forum Scraper at {datetime.now(timezone.utc)}")

    # Get posts from Jan 2025 to Aug 2025 by monthly chunks
    date_ranges = generate_monthly_date_ranges()
    all_ea_posts = []
    
    print(f"Fetching posts across {len(date_ranges)} monthly date ranges...")
    
    for after_date, before_date in date_ranges:
        ea_raw_chunk = get_forum_posts_by_date_range(EA_API_URL, after_date, before_date)
        ea_posts_chunk = filter_ea_posts(ea_raw_chunk)
        all_ea_posts.extend(ea_posts_chunk)
        print(f"  -> {after_date} to {before_date}: {len(ea_posts_chunk)} posts after filtering")

    print(f"\nTotal posts collected across all date ranges: {len(all_ea_posts)}")
    ea_posts = all_ea_posts

    combined_filtered_posts = ea_posts
    initial_filtered_count = len(combined_filtered_posts)
    print(f"\n--- Total posts after initial filtering: {initial_filtered_count} ---")

    unique_posts = choose_highest_score(combined_filtered_posts)
    total_unique_count = len(unique_posts)

    if not unique_posts:
        print("\nNo unique posts to process. Exiting.")
        return

    if DEBUG_MODE:
        # Process first post thoroughly to show all data we can capture
        print(f"\n=== DEBUG MODE: PROCESSING FIRST POST THOROUGHLY ===")
        
        if not unique_posts:
            print("No posts to process!")
            return
            
        first_post = unique_posts[0]
        print(f"\n--- FIRST POST RAW JSON ---")
        print(json.dumps(first_post, indent=2, default=str))
        
        # Now let's process it like we would for the database
        print(f"\n--- PROCESSING FIRST POST FOR DATABASE ---")
        post_id = first_post.get('_id', 'N/A')
        title = first_post.get('title', 'Untitled')
        print(f"Post ID: {post_id}")
        print(f"Title: {title}")
        
        # Process all the available fields
        processed_data = {}
        
        # Basic fields
        processed_data['post_id'] = post_id
        processed_data['title'] = title
        processed_data['title_normalized'] = normalise_title(title)
        processed_data['page_url'] = first_post.get('pageUrl')
        processed_data['slug'] = first_post.get('slug')
        processed_data['url'] = first_post.get('url')
        
        # Content fields
        processed_data['html_body'] = first_post.get('htmlBody', '')
        processed_data['plaintext_excerpt'] = first_post.get('plaintextExcerpt')
        processed_data['excerpt'] = first_post.get('excerpt')
        processed_data['word_count_api'] = first_post.get('wordCount')
        processed_data['read_time_minutes_api'] = first_post.get('readTimeMinutes')
        
        # Engagement metrics
        processed_data['base_score'] = first_post.get('baseScore')
        processed_data['comment_count'] = first_post.get('commentCount')
        processed_data['vote_count'] = first_post.get('voteCount')
        processed_data['view_count'] = first_post.get('viewCount')
        processed_data['click_count'] = first_post.get('clickCount')
        
        # Timestamps
        processed_data['posted_at'] = first_post.get('postedAt')
        processed_data['created_at'] = first_post.get('createdAt')
        processed_data['modified_at'] = first_post.get('modifiedAt')
        processed_data['frontpage_date'] = first_post.get('frontpageDate')
        processed_data['curated_date'] = first_post.get('curatedDate')
        processed_data['reviewed_date'] = first_post.get('reviewedDate')
        
        # Post type and status
        processed_data['status'] = first_post.get('status')
        processed_data['draft'] = first_post.get('draft')
        processed_data['is_event'] = first_post.get('isEvent')
        processed_data['shortform'] = first_post.get('shortform')
        processed_data['question'] = first_post.get('question')
        processed_data['af'] = first_post.get('af')  # Alignment Forum
        
        # Event fields
        if first_post.get('isEvent'):
            processed_data['start_time'] = first_post.get('startTime')
            processed_data['end_time'] = first_post.get('endTime')
            processed_data['location'] = first_post.get('location')
            processed_data['google_location'] = first_post.get('googleLocation')
            processed_data['website'] = first_post.get('website')
            processed_data['contact_info'] = first_post.get('contactInfo')
            processed_data['rsvps'] = first_post.get('rsvps')
        
        # Author information
        user = first_post.get('user', {})
        processed_data['author_id'] = user.get('_id')
        processed_data['author_username'] = user.get('username')
        processed_data['author_display_name'] = user.get('displayName')
        processed_data['author_slug'] = user.get('slug')
        processed_data['author_karma'] = user.get('karma')
        processed_data['author_post_count'] = user.get('postCount')
        processed_data['author_comment_count'] = user.get('commentCount')
        processed_data['author_created_at'] = user.get('createdAt')
        processed_data['author_website'] = user.get('website')
        processed_data['author_job_title'] = user.get('jobTitle')
        processed_data['author_organization'] = user.get('organization')
        processed_data['author_career_stage'] = user.get('careerStage')
        processed_data['author_location'] = user.get('location')
        
        # Author bio
        author_bio = user.get('bio', {})
        if author_bio:
            processed_data['author_bio_html'] = author_bio.get('html')
            processed_data['author_bio_plaintext'] = author_bio.get('plaintextDescription')
            processed_data['author_bio_word_count'] = author_bio.get('wordCount')
        
        # Coauthors
        coauthors = first_post.get('coauthors', [])
        if coauthors:
            processed_data['coauthor_ids'] = [c.get('_id') for c in coauthors]
            processed_data['coauthor_names'] = [c.get('displayName') for c in coauthors]
            processed_data['coauthor_usernames'] = [c.get('username') for c in coauthors]
        
        # Tags with full information
        tags = first_post.get('tags', [])
        if tags:
            processed_data['tag_ids'] = [t.get('_id') for t in tags]
            processed_data['tag_names'] = [t.get('name') for t in tags]
            processed_data['tag_slugs'] = [t.get('slug') for t in tags]
            processed_data['core_tags'] = [t.get('name') for t in tags if t.get('core')]
            processed_data['tag_post_counts'] = [t.get('postCount') for t in tags]
            
            # Tag descriptions
            tag_descriptions = []
            for tag in tags:
                desc = tag.get('description', {})
                if desc and desc.get('html'):
                    tag_descriptions.append({
                        'tag_name': tag.get('name'),
                        'description_html': desc.get('html'),
                        'description_plaintext': desc.get('plaintextDescription'),
                        'description_word_count': desc.get('wordCount')
                    })
            processed_data['tag_descriptions'] = tag_descriptions
        
        # Content versions
        contents = first_post.get('contents', {})
        if contents:
            processed_data['content_id'] = contents.get('_id')
            processed_data['content_html'] = contents.get('html')
            processed_data['content_plaintext'] = contents.get('plaintextDescription')
            processed_data['content_word_count'] = contents.get('wordCount')
            processed_data['content_version'] = contents.get('version')
            processed_data['content_edited_at'] = contents.get('editedAt')
            processed_data['content_commit_message'] = contents.get('commitMessage')
        
        print(f"\n--- PROCESSED DATA STRUCTURE ---")
        for key, value in processed_data.items():
            if isinstance(value, (str, int, float, bool)) and value is not None:
                print(f"{key}: {value}")
            elif isinstance(value, list) and value:
                print(f"{key}: {value}")
            elif value is not None:
                print(f"{key}: [Complex object - {type(value).__name__}]")
        
        return

    conn = None
    processed_count = 0
    affected_rows_count = 0
    failed_analysis_count = 0
    batch_data = []
    total_db_failures = 0
    embedding_failures_count = 0
    total_skipped_recorded_in_db_count = 0
    
    # Comment processing variables
    all_comment_batch_data = []
    total_comments_processed = 0

    try:
        print("\n--- Connecting to Database ---")
        conn = psycopg2.connect(DATABASE_URL)
        conn.autocommit = False
        register_vector(conn)
        print("Database connection successful.")

        print("Initializing OpenAI client...")
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
        logging.info("OpenAI client initialized.")

        with conn.cursor() as cur:
            print(f"Fetching existing normalized titles from '{TARGET_TABLE}' table...")
            cur.execute(f"SELECT title_normalized FROM {TARGET_TABLE}") 
            existing_titles = {row[0] for row in cur.fetchall()}
            print(f"--> Found {len(existing_titles):,} existing titles.")

            print("Fetching already skipped normalized titles...")
            cur.execute(f"SELECT title_normalized FROM {TARGET_TABLE}_skipped")
            already_skipped = {r[0] for r in cur.fetchall()}
            print(f"--> Found {len(already_skipped):,} already skipped titles.")

            print(f"\n--- Starting Processing for {total_unique_count} Unique Posts ---")
            for i, post_data_raw in enumerate(unique_posts):
                processed_count += 1
                post_id_source = post_data_raw.get('_id', 'N/A')
                title = post_data_raw.get('title', 'Untitled')
                source_url = post_data_raw.get('pageUrl', 'N/A')
                print(f"\n[{processed_count}/{total_unique_count}] Processing: '{title[:70]}...' (ID: {post_id_source})")

                norm_title = normalise_title(title)
                if norm_title in already_skipped:
                    print(f"  -> Skipping (already marked as skipped): '{norm_title}'.")
                    continue
                if norm_title in existing_titles:
                    print(f"  -> Post already exists in '{TARGET_TABLE}' table - processing comments only...")
                    
                    # Still fetch and process comments for existing posts
                    post_id_source = post_data_raw.get('_id', 'N/A')
                    expected_comment_count = safe_int_or_none(post_data_raw.get('commentCount')) or 0
                    
                    if expected_comment_count > 0:
                        print(f"  -> Fetching {expected_comment_count} expected comments for existing post...")
                        all_comments = get_all_comments_for_post(EA_API_URL, post_id_source)
                        
                        if all_comments:
                            print(f"  -> Processing {len(all_comments)} comments for database...")
                            comment_batch_data = []
                            for comment in all_comments:
                                try:
                                    comment_tuple = process_comment_for_db(comment, post_id_source)
                                    comment_batch_data.append(comment_tuple)
                                except Exception as e:
                                    logging.warning(f"Failed to process comment {comment.get('_id', 'unknown')}: {e}")
                            
                            if comment_batch_data:
                                # Insert comments immediately
                                try:
                                    print(f"  -> Inserting {len(comment_batch_data)} comments...")
                                    extras.execute_batch(cur, COMMENT_INSERT_SQL, comment_batch_data)
                                    conn.commit()
                                    _stats['comments_saved'] += len(comment_batch_data)
                                    print(f"  -> Successfully inserted {len(comment_batch_data)} comments!")
                                except psycopg2.Error as e:
                                    _stats['comments_failed'] += len(comment_batch_data)
                                    logging.error(f"Failed to insert comments for existing post {post_id_source}: {e}")
                                    conn.rollback()
                        else:
                            print(f"  -> No comments retrieved (API issue)")
                    else:
                        print(f"  -> Post has 0 comments, skipping comment processing")
                    
                    continue

                # --- Initialize data for the new schema ---
                post_uuid = generate_uuid_str()
                generated_title = title # As per discussion, use original title for now
                
                html_body = post_data_raw.get('htmlBody', '') or ""
                cleaned_html_for_processing = ""
                full_content_md = None # This will be the markdown content for DB

                # --- Clean HTML and Convert to Markdown ---
                if html_body:
                    try:
                        soup = BeautifulSoup(html_body, 'html.parser')
                        for element in soup(["script", "style", "noscript"]): element.decompose()
                        cleaned_html_for_processing = str(soup) # Used for link extraction
                        full_content_md = markdownify(cleaned_html_for_processing, heading_style="ATX", bullets="-")
                        print("  -> HTML cleaned and Markdown conversion successful.")
                    except Exception as e:
                        logging.error(f"HTML/Markdown processing failed for '{title[:50]}...': {e}", exc_info=True)
                        record_skip(cur, post_id_source, norm_title, source_url)
                        conn.commit(); already_skipped.add(norm_title); total_skipped_recorded_in_db_count += 1
                        continue
                else: # No HTML body
                    print("  -> Post has no HTML body. Some features like full_content, word_count will be empty.")
                    # We might still want to process posts with no body if they have titles/tags for other analyses
                    # If no body means skip, then add:
                    # record_skip(cur, post_id_source, norm_title, source_url)
                    # conn.commit(); already_skipped.add(norm_title); total_skipped_recorded_in_db_count += 1
                    # continue
                    full_content_md = "" # Ensure it's an empty string not None if proceeding

                # --- Calculate Word Count & Reading Time ---
                word_count, reading_time_minutes = calculate_word_count_and_reading_time(full_content_md)
                print(f"  -> Word Count: {word_count}, Reading Time: {reading_time_minutes} min")

                # --- Extract External Links ---
                external_links = extract_external_links(cleaned_html_for_processing)
                print(f"  -> External Links: {len(external_links) if external_links else 0} found")
                
                # --- Skipping Gemini Analyses for now ---
                analysis_this_post_failed = False
                print("  -> Skipping Gemini analyses (summaries, clusters, key insights)...")
                # short_summary_text = generate_short_summary(full_content_md)
                # if short_summary_text.startswith("Error:") or short_summary_text == "Content was empty.":
                #     analysis_this_post_failed = True; short_summary_text = None
                short_summary_text = None
                
                # long_summary_text = generate_long_summary(full_content_md)
                # if long_summary_text.startswith("Error:") or long_summary_text == "Content was empty.":
                #     analysis_this_post_failed = True; long_summary_text = None
                long_summary_text = None

                # Note: Temporarily commenting out advanced analysis functions
                # key_implication_text = generate_key_implication_text(full_content_md)
                # if key_implication_text.startswith("Error:") or key_implication_text == "Content was empty.":
                #     analysis_this_post_failed = True; key_implication_text = None
                key_implication_text = None

                # source_tags_for_gemini = [t.get("name", "N/A") for t in post_data_raw.get("tags", []) if t]
                # cluster_info = generate_feed_cluster_and_tags(title, source_tags_for_gemini, full_content_md)
                # feed_cluster_text, feed_tags_list = None, None
                # if isinstance(cluster_info, dict) and "error" not in cluster_info:
                #     feed_cluster_text = cluster_info.get("cluster")
                #     feed_tags_list = cluster_info.get("tags")
                # else:
                #     analysis_this_post_failed = True
                feed_cluster_text, feed_tags_list = None, None
                
                # Since we're skipping analyses, no failures to track
                # if analysis_this_post_failed:
                #     failed_analysis_count += 1
                #     print("  -> One or more Gemini analyses failed for this post.")
                # else:
                #     print("  -> Gemini analyses completed.")
                print("  -> Gemini analyses skipped.")

                # --- Fetch and Process Comments Data ---
                print("  -> Fetching all comments for this post...")
                source_api_url = EA_API_URL
                
                # Get expected comment count for validation
                expected_comment_count = safe_int_or_none(post_data_raw.get('commentCount')) or 0

                all_comments = get_all_comments_for_post(source_api_url, post_id_source)
                
                comment_batch_data = []
                if all_comments:
                    actual_comment_count = len(all_comments)
                    print(f"  -> Found {actual_comment_count} comments to process.")
                    
                    # Log comment retrieval efficiency
                    if expected_comment_count > 0:
                        retrieval_rate = (actual_comment_count / expected_comment_count) * 100
                        if actual_comment_count == expected_comment_count:
                            print(f"  -> ✓ Perfect retrieval: {actual_comment_count}/{expected_comment_count} ({retrieval_rate:.0f}%)")
                        elif actual_comment_count < expected_comment_count:
                            missing_comments = expected_comment_count - actual_comment_count
                            print(f"  -> ⚠ Partial retrieval: {actual_comment_count}/{expected_comment_count} ({retrieval_rate:.0f}%) - Missing {missing_comments} comments")
                            logging.warning(f"Comment retrieval incomplete for post {post_id_source}: got {actual_comment_count}/{expected_comment_count} ({retrieval_rate:.1f}%)")
                        else:
                            print(f"  -> ⚠ Over-retrieval: {actual_comment_count}/{expected_comment_count} ({retrieval_rate:.0f}%) - May include nested/reply comments")
                    
                    # Validate comment count
                    if actual_comment_count > expected_comment_count * 2:  # Allow 2x buffer for nested comments
                        print(f"  -> WARNING: Fetched {actual_comment_count} comments but post reports {expected_comment_count}!")
                        print(f"  -> This suggests a data issue. Limiting to first {expected_comment_count * 2} comments.")
                        all_comments = all_comments[:expected_comment_count * 2]
                        print(f"  -> Proceeding with {len(all_comments)} comments.")
                    
                    # Process each comment for database insertion
                    for comment in all_comments:
                        try:
                            comment_tuple = process_comment_for_db(comment, post_id_source)
                            comment_batch_data.append(comment_tuple)
                        except Exception as e:
                            logging.warning(f"Failed to process comment {comment.get('_id', 'unknown')}: {e}")
                            continue
                    
                    print(f"  -> Prepared {len(comment_batch_data)} comments for database insertion.")
                else:
                    print("  -> No comments found for this post.")

                # --- Extract Other Metadata from Raw Post ---
                source_type = post_data_raw.get('source_type', 'Unknown')
                score_val = safe_int_or_none(post_data_raw.get('baseScore'))
                comment_count_val = safe_int_or_none(post_data_raw.get('commentCount'))
                
                published_date_dt = iso_to_dt(post_data_raw.get('postedAt'))
                source_updated_at_dt = iso_to_dt(post_data_raw.get('createdAt'))

                # Authors
                authors_display_list = []
                authors_ids_list = []
                if post_data_raw.get('user'):
                    if post_data_raw['user'].get('displayName'): authors_display_list.append(post_data_raw['user']['displayName'])
                    if post_data_raw['user'].get('_id'): authors_ids_list.append(post_data_raw['user']['_id'])
                if post_data_raw.get('coauthors'):
                    for coauthor in post_data_raw['coauthors']:
                        if coauthor.get('displayName'): authors_display_list.append(coauthor['displayName'])
                        if coauthor.get('_id'): authors_ids_list.append(coauthor['_id'])
                authors_display_list = sorted(list(set(authors_display_list))) or ['Unknown']
                authors_ids_list = sorted(list(set(authors_ids_list))) or ['unknown_id']


                # Source Tags
                source_tag_ids_list = None
                source_tag_names_list = None
                if post_data_raw.get("tags"):
                    source_tag_ids_list = sorted(list(set(t['_id'] for t in post_data_raw["tags"] if t and t.get('_id'))))
                    source_tag_names_list = sorted(list(set(t['name'] for t in post_data_raw["tags"] if t and t.get('name'))))

                # Skip image URL extraction for now

                # --- Generate Embeddings ---
                print("  -> Generating title embedding only...")
                
                # Console log what we're embedding
                print(f"    - Title text for embedding (title_normalized): '{norm_title}'")

                embedding_short_vec, embedding_full_vec = generate_embeddings(
                    openai_client, norm_title, ""  # Only embed title, skip full content
                )
                if embedding_short_vec is None and norm_title: # only count as failure if there was a title to embed
                    embedding_failures_count += 1
                    print("    - Embedding generation failed or skipped.")
                else:
                    print("    - Embeddings generated (or skipped if no text).")
                
                # --- Prepare Data Tuple for Insertion (Matches DB_COLS) ---
                data_tuple = (
                    post_data_raw.get('_id', 'N/A'),    # post_id
                    title,                               # title
                    norm_title,                         # title_normalized
                    source_url,                         # page_url
                    html_body,                          # html_body
                    score_val,                          # base_score
                    comment_count_val,                  # comment_count
                    published_date_dt,                  # posted_at
                    datetime.now(timezone.utc),         # created_at
                    authors_ids_list[0] if authors_ids_list else None,  # author_id (first author)
                    authors_display_list[0] if authors_display_list else None,  # author_display_name
                    authors_ids_list[1:] if len(authors_ids_list) > 1 else None,  # coauthor_ids
                    authors_display_list[1:] if len(authors_display_list) > 1 else None,  # coauthor_names
                    source_tag_ids_list,               # tag_ids
                    source_tag_names_list,             # tag_names
                    full_content_md,                   # markdown_content
                    word_count,                        # word_count
                    reading_time_minutes,              # reading_time_minutes
                    external_links,                    # external_links
                    short_summary_text,                # short_summary
                    long_summary_text,                 # long_summary
                    embedding_short_vec,               # title_embedding
                    embedding_full_vec,                # content_embedding
                    source_type,                       # source_type
                    "1.0",                             # processing_version
                    None                               # processing_errors
                )
                
                if len(data_tuple) != NUM_DB_COLS:
                    logging.error(f"Tuple length mismatch for post ID {post_id_source}! Expected {NUM_DB_COLS}, got {len(data_tuple)}. Skipping this post.")
                    print(f"  ERROR: Tuple length mismatch for post ID {post_id_source}! Check logs. Skipping.")
                    # This is a critical error, should not happen if DB_COLS and tuple are aligned.
                    # Consider adding it to skipped_posts or raising an error.
                    record_skip(cur, post_id_source, norm_title, source_url) # Record as skip
                    conn.commit()
                    already_skipped.add(norm_title)
                    total_skipped_recorded_in_db_count += 1
                    continue


                batch_data.append(data_tuple)
                print(f"  -> Added post '{title[:50]}...' to batch (Size: {len(batch_data)}).")
                
                # Add comments to the batch
                if comment_batch_data:
                    all_comment_batch_data.extend(comment_batch_data)
                    total_comments_processed += len(comment_batch_data)
                    print(f"  -> Added {len(comment_batch_data)} comments to batch (Total comments: {len(all_comment_batch_data)}).")

                if len(batch_data) >= BATCH_SIZE:
                    print(f"\n--- Executing DB batch insert ({len(batch_data)} posts) ---")
                    try:
                        extras.execute_batch(cur, INSERT_SQL, batch_data) # Use execute_batch
                        conn.commit()
                        affected_rows_count += len(batch_data) # Assume all were processed (inserted or skipped by ON CONFLICT)
                        _stats['posts_saved'] += len(batch_data)
                        print(f"--- Batch insert successful. ---")
                        
                        # Insert comments if we have any
                        if all_comment_batch_data:
                            print(f"--- Executing DB batch insert ({len(all_comment_batch_data)} comments) ---")
                            try:
                                extras.execute_batch(cur, COMMENT_INSERT_SQL, all_comment_batch_data)
                                conn.commit()
                                _stats['comments_saved'] += len(all_comment_batch_data)
                                print(f"--- Comment batch insert successful. ---")
                            except psycopg2.Error as comment_err:
                                _stats['comments_failed'] += len(all_comment_batch_data)
                                logging.error(f"DB error during comment batch: {comment_err}", exc_info=True)
                                print(f"ERROR: DB error during comment batch: {comment_err}. Rolling back.")
                                conn.rollback()
                            finally:
                                all_comment_batch_data = []
                                
                    except psycopg2.Error as db_err: # Catch any psycopg2 error
                        _stats['posts_failed'] += len(batch_data)
                        logging.error(f"DB error during batch: {db_err}", exc_info=True)
                        print(f"ERROR: DB error during batch: {db_err}. Rolling back.")
                        conn.rollback()
                        total_db_failures += len(batch_data)
                    finally:
                        batch_data = []

            if batch_data: # Final batch
                print(f"\n--- Executing final DB batch insert ({len(batch_data)} posts) ---")
                try:
                    extras.execute_batch(cur, INSERT_SQL, batch_data)
                    conn.commit()
                    affected_rows_count += len(batch_data)
                    _stats['posts_saved'] += len(batch_data)
                    print(f"--- Final batch insert successful. ---")
                except psycopg2.Error as db_err:
                    _stats['posts_failed'] += len(batch_data)
                    logging.error(f"DB error during final batch: {db_err}", exc_info=True)
                    print(f"ERROR: DB error during final batch: {db_err}. Rolling back.")
                    conn.rollback()
                    total_db_failures += len(batch_data)
                finally:
                    batch_data = []
                    
            # Final comment batch insertion
            if all_comment_batch_data:
                print(f"\n--- Executing final comment batch insert ({len(all_comment_batch_data)} comments) ---")
                try:
                    extras.execute_batch(cur, COMMENT_INSERT_SQL, all_comment_batch_data)
                    conn.commit()
                    _stats['comments_saved'] += len(all_comment_batch_data)
                    print(f"--- Final comment batch insert successful. ---")
                except psycopg2.Error as comment_err:
                    _stats['comments_failed'] += len(all_comment_batch_data)
                    logging.error(f"DB error during final comment batch: {comment_err}", exc_info=True)
                    print(f"ERROR: DB error during final comment batch: {comment_err}. Rolling back.")
                    conn.rollback()
                finally:
                    all_comment_batch_data = []

    except psycopg2.OperationalError as e:
        logging.critical(f"FATAL: Database connection failed: {e}", exc_info=True)
    except Exception as e:
        logging.error(f"Unexpected error in main processing: {e}", exc_info=True)
        if conn: conn.rollback()
    finally:
        if conn:
            conn.close()
            print("\nDatabase connection closed.")

    duration = time.time() - start_time
    print("\n================================================================")
    print("--- Processing Summary ---")
    print(f"Total posts initially filtered: {initial_filtered_count}")
    print(f"Unique posts after deduplication: {total_unique_count}")
    print(f"Posts processed (attempted): {processed_count}")
    print(f"Posts with failed Gemini analysis: {failed_analysis_count}")
    print(f"Posts with failed OpenAI embedding: {embedding_failures_count}")
    print(f"Posts recorded in 'skipped_posts': {total_skipped_recorded_in_db_count}")
    print(f"Total rows processed in DB batches (estimate): {affected_rows_count}")
    print(f"Estimated rows in failed DB batches: {total_db_failures}")
    print(f"Total comments processed: {total_comments_processed}")
    print(f"Total execution time: {duration:.2f} seconds")
    print("================================================================")
    
    # Print final statistics
    _print_stats()
    
    logging.info(f"Script finished. Duration: {duration:.2f}s. Processed: {processed_count}. DB Success: {affected_rows_count}. DB Fail: {total_db_failures}.")

if __name__ == "__main__":
    main()
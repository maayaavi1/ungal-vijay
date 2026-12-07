import os
import re
import asyncio
import logging
import datetime
from collections import Counter
from typing import Dict, Any, List, Optional

from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client, Client
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. Configuration & Logging
# ---------------------------------------------------------------------------
load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ungal_vijay_v4")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
if SUPABASE_URL.endswith("/rest/v1"):
    SUPABASE_URL = SUPABASE_URL[:-8].rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()

GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live").strip()
GEMINI_LIVE_VOICE = os.getenv("GEMINI_LIVE_VOICE", "Aoede").strip()
GEMINI_LIVE_LANGUAGE = os.getenv("GEMINI_LIVE_LANGUAGE", "ta-IN").strip()
GEMINI_LIVE_TEMPERATURE = float(os.getenv("GEMINI_LIVE_TEMPERATURE", "0.15"))
EMBEDDING_MODEL = "gemini-embedding-001"
PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")

# Load System Prompt
prompt_candidates = [
    os.path.join(os.path.dirname(__file__), "system_prompt.txt"),
    os.path.join(os.getcwd(), "system_prompt.txt"),
    os.path.join(os.path.dirname(__file__), "..", "system_prompt.txt"),
]
SYSTEM_PROMPT = ""
for p in prompt_candidates:
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                SYSTEM_PROMPT = f.read()
            logger.info(f"Loaded system prompt from: {p}")
            break
        except Exception as e:
            logger.warning(f"Could not load system prompt from {p}: {e}")

if not SYSTEM_PROMPT:
    SYSTEM_PROMPT = (
        "You are the Tamil Nadu Government Welfare Schemes Voice AI helpline counselor. "
        "Speak in simple, respectful spoken Tamil with everyday public administrative nouns."
    )

OPENING_GREETING = (
    "வணக்கம்! இது தமிழ்நாடு அரசு நலத் திட்டங்கள் ஹெல்ப்லைன். உங்களுக்கு என்ன தகவல் வேணும் சொல்லுங்க?"
)

# Initialize Google GenAI clients safely
ai_client: Optional[genai.Client] = None
embed_client: Optional[genai.Client] = None
if GEMINI_API_KEY:
    try:
        ai_client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(api_version="v1alpha"))
        embed_client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Google GenAI clients initialized (v1alpha Live + Embeddings).")
    except Exception as e:
        logger.error(f"Failed to initialize Google GenAI client: {e}")
else:
    logger.warning("GEMINI_API_KEY is not set in environment. It will be required for tokens and embeddings.")

# ---------------------------------------------------------------------------
# 2. Welfare Scheme Fallback Data (Synced with Live Supabase Schema)
# ---------------------------------------------------------------------------
FALLBACK_SCHEMES: List[Dict[str, Any]] = [
    {
        "id": "kmut-001",
        "name_en": "Kalaignar Magalir Urimai Thogai (KMUT)",
        "name_ta": "கலைஞர் மகளிர் உரிமைத் தொகை திட்டம்",
        "category": "monthly_financial_aid",
        "location_type": ["any"],
        "brief_benefit_en": "Direct Benefit Transfer of Rs. 1,000 per month credited on the 15th to eligible women heads of families.",
        "prerequisite_summary_en": "Woman head of family (age 21+), annual family income below Rs. 2.5 lakh, one woman per Smart Ration Card.",
        "benefits_en": "Rs. 1,000 per month deposited directly into beneficiary bank account via DBT.",
        "gender": ["female", "transgender"],
        "min_age": 21,
        "max_age": None,
        "marital_status": ["any"],
        "max_income": 250000,
        "community": ["any"],
        "application_procedure_en": "Apply through special camps held at local ration shops / e-Sevai centers or kmut.tn.gov.in.",
        "required_documents_ta": ["குடும்ப ஸ்மார்ட் கார்டு", "ஆதார் அட்டை", "வங்கி கணக்கு புத்தகம்", "மின் கட்டண அட்டை"],
        "required_documents_en": ["Smart Family Ration Card", "Aadhaar Card", "Bank Passbook", "EB Consumer Card"],
        "portal_url": "kmut.tn.gov.in",
        "helpline": "044-25619200",
        "officer_contact_ta": "மண்டல வருவாய் அலுவலர் / வட்டாட்சியர் (Tahsildar)",
        "special_conditions": ["female_head_of_family"],
    },
    {
        "id": "pudhumai-penn-002",
        "name_en": "Pudhumai Penn Scheme — Moovalur Ramamirtham Ammaiyar Higher Education Assurance Scheme",
        "name_ta": "புதுமைப் பெண் திட்டம் - மூவலூர் ராமாமிர்தம் அம்மையார் உயர்கல்வி உறுதித் திட்டம்",
        "category": "education_scholarship",
        "location_type": ["any"],
        "brief_benefit_en": "Monthly financial stipend of Rs. 1,000 for girl students pursuing their first higher education degree or diploma.",
        "prerequisite_summary_en": "Girl student (age 17+) in her first college degree/diploma who studied Classes 6 to 12 in a TN Government or Government-aided school.",
        "benefits_en": "Rs. 1,000 per month paid until completion of degree/diploma.",
        "gender": ["female"],
        "min_age": 17,
        "max_age": None,
        "marital_status": ["single", "any"],
        "max_income": None,
        "community": ["any"],
        "application_procedure_en": "Apply online through penkalvi.tn.gov.in via college nodal officer.",
        "required_documents_ta": ["6-12 அரசு பள்ளி கல்வி சான்றிதழ்", "கல்லூரி சேர்க்கை அட்டை", "ஆதார் அட்டை", "வங்கி கணக்கு புத்தகம்"],
        "required_documents_en": ["Class 6-12 Govt school proof", "College admission proof", "Aadhaar Card", "Bank Passbook"],
        "portal_url": "penkalvi.tn.gov.in",
        "helpline": "1100",
        "officer_contact_ta": "கல்லூரி திட்ட ஒருங்கிணைப்பாளர் / மாவட்ட சமூக நல அலுவலர்",
        "special_conditions": ["studied_in_govt_or_aided_school_class_6_to_12"],
    },
    {
        "id": "sewing-machine-005",
        "name_en": "Sathiyavanimuthu Ammaiyar Ninaivu Free Supply of Sewing Machine Scheme",
        "name_ta": "சத்தியவாணி முத்து அம்மையார் நினைவு இலவச தையல் இயந்திரம் வழங்கும் திட்டம்",
        "category": "self_employment_business",
        "location_type": ["any"],
        "brief_benefit_en": "Free complete sewing machine with accessories for self-employment of underprivileged women.",
        "prerequisite_summary_en": "Age 20-40, annual income up to Rs. 72,000, AND must hold a tailoring training certificate (minimum 6 months).",
        "benefits_en": "Free sewing machine provided for self-employment livelihood.",
        "gender": ["female", "transgender"],
        "min_age": 20,
        "max_age": 40,
        "marital_status": ["widow", "deserted", "destitute", "single", "married", "any"],
        "max_income": 72000,
        "community": ["any"],
        "application_procedure_en": "Apply through e-Sevai / Common Service Centres.",
        "required_documents_ta": ["தையல் பயிற்சி சான்றிதழ் (குறைந்தது 6 மாதங்கள்)", "வருமான சான்றிதழ்", "ஆதரவற்ற விதவை / கணவனால் கைவிடப்பட்டோர் சான்றிதழ்"],
        "required_documents_en": ["Tailoring training certificate (6 months)", "Income certificate", "Widow / Deserted certificate"],
        "portal_url": "tnesevai.tn.gov.in",
        "helpline": "044-24351885",
        "officer_contact_ta": "மாவட்ட சமூக நல அலுவலர் (DSWO)",
        "special_conditions": ["tailoring_trained"],
    },
    {
        "id": "goat-sheep-006",
        "name_en": "Vetri Magalir Goat Rearing Scheme",
        "name_ta": "வெற்றி மகளிர் ஆடு வளர்ப்புத் திட்டம்",
        "category": "livelihood_livestock",
        "location_type": ["rural"],
        "brief_benefit_en": "Free distribution of 5 goats or sheep with 100% capital subsidy for rural marginalized women.",
        "prerequisite_summary_en": "Permanent rural village panchayat resident (age 18+) belonging to destitute widow, deserted wife, differently-abled, or transgender category.",
        "benefits_en": "5 goats or sheep given free of cost with 100% capital subsidy.",
        "gender": ["female", "transgender"],
        "min_age": 18,
        "max_age": None,
        "marital_status": ["widow", "deserted", "destitute", "any"],
        "max_income": None,
        "community": ["any"],
        "application_procedure_en": "Apply via village panchayat / Animal Husbandry Veterinary Assistant Surgeon.",
        "required_documents_ta": ["ஊரக வசிப்பிடச் சான்று (VAO)", "ஆதரவற்ற விதவை / கணவனால் கைவிடப்பட்டோர் / மாற்றுத்திறனாளி / திருநங்கை சான்று", "ஆதார் அட்டை", "குடும்ப ஸ்மார்ட் கார்டு"],
        "required_documents_en": ["Rural Nativity Certificate (VAO)", "Vulnerability proof", "Aadhaar Card", "Smart Ration Card"],
        "portal_url": "",
        "helpline": "1962",
        "officer_contact_ta": "கால்நடை பராமரிப்பு மண்டல இணை இயக்குநர் / கால்நடை உதவி மருத்துவர்",
        "special_conditions": ["rural_only", "destitute_widow", "deserted_wife", "differently_abled", "transgender"],
    },
    {
        "id": "thai-maaman-007",
        "name_en": "Thai Maaman Thanga Mothiram Thittam",
        "name_ta": "தாய்மாமன் தங்க மோதிரம் திட்டம்",
        "category": "maternal_child",
        "location_type": ["any"],
        "brief_benefit_en": "Free 1-gram 22-carat gold ring for every newborn baby delivered in a Government hospital.",
        "prerequisite_summary_en": "Newborn baby must be delivered in a Tamil Nadu Government hospital (no income or caste restrictions; no separate application form needed—hospital verifies Mother's Aadhaar, PICME & RCH ID at discharge).",
        "benefits_en": "One 1-gram 22-carat gold ring presented to newborn delivered in a TN Government hospital.",
        "gender": ["female", "any"],
        "min_age": None,
        "max_age": None,
        "marital_status": ["any"],
        "max_income": None,
        "community": ["any"],
        "application_procedure_en": "No separate application form required. Hospital automatically verifies Mother's Aadhaar card, PICME number, RCH ID card, and delivery discharge summary at discharge.",
        "required_documents_ta": ["பிக்மி (PICME) பதிவு எண்", "RCH அடையாள அட்டை", "அரசு மருத்துவமனை பிரசவ டிஸ்சார்ஜ் சீட்டு", "தாயின் ஆதார் அட்டை"],
        "required_documents_en": ["PICME Registration Number", "RCH ID card", "Govt Hospital Discharge Summary", "Mother Aadhaar Card"],
        "portal_url": "",
        "helpline": None,
        "officer_contact_ta": "மருத்துவ அலுவலர் / மருத்துவமனை கண்காணிப்பாளர்",
        "special_conditions": ["delivery_in_govt_hospital", "newborn", "picme_registered"],
    },
]

STOP_WORDS = {
    "scheme", "schemes", "thittam", "thittangal", "for", "the", "a", "an",
    "in", "of", "and", "to", "arasu", "government", "tamil", "nadu", "service",
    "pathi", "solla", "sollunga", "irukka", "kedaikkuma", "details", "enna",
    "sevai", "help", "helpline", "about", "edhaavadhu", "please", "any", "with",
    # Vague discovery & redundant demographic words (kept in conversation, not strict-filtered)
    "work", "working", "job", "employment", "unemployed", "livelihood",
    "support", "assistance", "welfare", "benefit", "benefits", "aid", "money",
    "financial", "woman", "women", "female", "male", "man", "rural", "village",
    "gramam", "urban", "town", "city", "widow", "person", "people", "need",
    "looking", "want", "give", "get", "available", "vele", "seiyama", "panra",
}

SELECT_COLUMNS_NO_EMBEDDING = (
    "id, name_en, name_ta, department_en, department_ta, objective_en, benefits_en, "
    "application_procedure_en, required_documents_en, required_documents_ta, "
    "officer_contact_en, officer_contact_ta, portal_url, helpline, "
    "min_age, max_age, max_income, gender, marital_status, community, education_level, "
    "special_conditions, brief_benefit_en, category, location_type, prerequisite_summary_en"
)

# ---------------------------------------------------------------------------
# 3. Database Repository (Supabase Hybrid Search + Local Cache)
# ---------------------------------------------------------------------------
class SchemeRepository:
    def __init__(self, url: str, key: str):
        self.client: Optional[Client] = None
        if url and key:
            try:
                self.client = create_client(url, key)
                logger.info("Supabase client created successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Supabase client: {e}")
        else:
            logger.warning("Supabase credentials missing. Using embedded fallback schemes.")

        self.cached_schemes: List[Dict[str, Any]] = list(FALLBACK_SCHEMES)
        self._query_embedding_cache: Dict[str, str] = {}

    async def warm_up_cache(self):
        """Preloads scheme metadata from Supabase into memory (excluding vector blobs)."""
        if not self.client:
            return
        try:
            response = await asyncio.to_thread(
                lambda: self.client.table("schemes").select(SELECT_COLUMNS_NO_EMBEDDING).execute()
            )
            if response.data and len(response.data) > 0:
                self.cached_schemes = response.data
                logger.info(f"Supabase cache initialized: {len(self.cached_schemes)} schemes loaded.")
            else:
                logger.info("Supabase query returned empty. Keeping fallback schemes.")
        except Exception as e:
            logger.error(f"Error fetching schemes from Supabase during warmup: {e}. Keeping fallback schemes.")

    def _clean_query(self, query: Optional[str]) -> Optional[str]:
        if not query or not isinstance(query, str):
            return None
        raw_tokens = re.sub(r"[^\w\s\u0B80-\u0BFF]", " ", query.strip()).split()
        kept = [t for t in raw_tokens if t.lower() not in STOP_WORDS and len(t) > 1]
        cleaned = " ".join(kept).strip()
        return cleaned or None

    async def _embed_query(self, clean_query: str) -> Optional[str]:
        if clean_query in self._query_embedding_cache:
            return self._query_embedding_cache[clean_query]
        if not embed_client:
            return None
        try:
            resp = await asyncio.to_thread(
                lambda: embed_client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=clean_query,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_QUERY",
                        output_dimensionality=768,
                    ),
                )
            )
            vec_vals = resp.embeddings[0].values
            vec_str = "[" + ",".join(f"{v:.7f}" for v in vec_vals) + "]"
            if len(self._query_embedding_cache) > 256:
                self._query_embedding_cache.clear()
            self._query_embedding_cache[clean_query] = vec_str
            return vec_str
        except Exception as e:
            logger.warning(f"Embedding generation failed (continuing with lexical/metadata search): {e}")
            return None

    async def search_schemes_hybrid(
        self,
        query: Optional[str] = None,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        marital_status: Optional[str] = None,
        income: Optional[int] = None,
        community: Optional[str] = None,
        location_type: Optional[str] = None,
        category: Optional[str] = None,
    ) -> tuple[List[Dict[str, Any]], bool]:
        """
        Runs hybrid retrieval (SQL hard filters + pgvector + FTS + pg_trgm via Supabase RPC).
        Returns (matched_schemes, has_query).
        """
        clean_q = self._clean_query(query)
        has_query = clean_q is not None

        if self.client:
            try:
                embed_parts = [clean_q] if clean_q else []
                if clean_q:
                    if marital_status:
                        embed_parts.append(marital_status.strip())
                    if location_type:
                        embed_parts.append(location_type.strip())
                embed_text = " ".join(embed_parts).strip()
                q_emb = await self._embed_query(embed_text) if embed_text else None
                rpc_params = {
                    "p_query": clean_q,
                    "p_query_embedding": q_emb,
                    "p_age": int(age) if age is not None else None,
                    "p_gender": gender.lower().strip() if gender else None,
                    "p_marital_status": marital_status.lower().strip() if marital_status else None,
                    "p_income": int(income) if income is not None else None,
                    "p_community": community.lower().strip() if community else None,
                    "p_location_type": location_type.lower().strip() if location_type else None,
                    "p_category": None,
                    "p_limit": 50,
                }
                res = await asyncio.to_thread(
                    lambda: self.client.rpc("hybrid_search_schemes", rpc_params).execute()
                )
                rows = res.data or []

                if has_query and rows:
                    # Continuous confidence scoring preserves clear semantic wins & blocks out-of-scope noise
                    loc_norm = location_type.lower().strip() if location_type else None
                    mar_norm = marital_status.lower().strip() if marital_status else None
                    scored_rows = []
                    for r in rows:
                        sem = float(r.get("semantic_similarity") or 0.0)
                        trgm = float(r.get("trgm_similarity") or 0.0)
                        fts = float(r.get("fts_rank") or 0.0)
                        if sem >= 0.605 or trgm >= 0.42 or fts >= 0.8:
                            spec_boost = 0.0
                            r_locs = [str(x).lower() for x in (r.get("location_type") or [])]
                            r_mars = [str(x).lower() for x in (r.get("marital_status") or [])]
                            if loc_norm and loc_norm in r_locs and "any" not in r_locs:
                                spec_boost += 0.03
                            if mar_norm and mar_norm in r_mars and "any" not in r_mars:
                                spec_boost += 0.03
                            hybrid_score = (
                                0.65 * sem
                                + 0.20 * min(1.0, trgm)
                                + 0.15 * min(1.0, fts / 2.0)
                                + spec_boost
                            )
                            r["_hybrid_score"] = hybrid_score
                            scored_rows.append(r)

                    scored_rows.sort(key=lambda x: x["_hybrid_score"], reverse=True)
                    rows = scored_rows

                return rows, has_query
            except Exception as e:
                logger.error(f"Supabase hybrid_search_schemes RPC failed; falling back to local cache: {e}")

        # Local Fallback Filtering
        return self._local_fallback_search(
            clean_q=clean_q,
            age=age,
            gender=gender,
            marital_status=marital_status,
            income=income,
            community=community,
            location_type=location_type,
            category=category,
        ), has_query

    def _local_fallback_search(
        self,
        clean_q: Optional[str] = None,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        marital_status: Optional[str] = None,
        income: Optional[int] = None,
        community: Optional[str] = None,
        location_type: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        results = list(self.cached_schemes)

        def match_tokens(field_val, target_val):
            if not field_val or not target_val:
                return True
            cats = {str(x).strip().lower() for x in (field_val if isinstance(field_val, list) else [field_val]) if str(x).strip()}
            if "any" in cats or "all" in cats:
                return True
            return target_val.strip().lower() in cats

        if gender:
            results = [s for s in results if match_tokens(s.get("gender"), gender)]
        if marital_status:
            results = [s for s in results if match_tokens(s.get("marital_status"), marital_status)]
        if community:
            results = [s for s in results if match_tokens(s.get("community"), community)]
        if location_type:
            results = [s for s in results if match_tokens(s.get("location_type"), location_type)]
        if category:
            results = [s for s in results if (s.get("category") or "").lower() == category.lower().strip()]
        if age is not None:
            age_val = int(age)
            results = [
                s for s in results
                if (s.get("min_age") is None or age_val >= int(s["min_age"]))
                and (s.get("max_age") is None or age_val <= int(s["max_age"]))
            ]
        if income is not None:
            inc_val = int(income)
            results = [
                s for s in results
                if s.get("max_income") is None or inc_val <= int(s["max_income"])
            ]

        if clean_q:
            terms = [t.lower() for t in clean_q.split() if len(t) > 2]
            scored = []
            for s in results:
                blob = " ".join([
                    str(s.get("name_en") or ""),
                    str(s.get("name_ta") or ""),
                    str(s.get("brief_benefit_en") or ""),
                    str(s.get("objective_en") or ""),
                ]).lower()
                hits = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}", blob))
                if hits > 0:
                    s_copy = dict(s)
                    s_copy["_hybrid_score"] = float(hits)
                    scored.append(s_copy)
            scored.sort(key=lambda x: x["_hybrid_score"], reverse=True)
            results = scored

        return results

    def get_scheme_by_id_or_name(self, identifier: str) -> Optional[Dict[str, Any]]:
        if not identifier:
            return None
        ident_lower = identifier.lower().strip()
        for s in self.cached_schemes:
            if str(s.get("id")) == identifier:
                return s
            if (s.get("name_en") or "").lower().strip() == ident_lower:
                return s
            if (s.get("name_ta") or "").lower().strip() == ident_lower:
                return s
        for s in self.cached_schemes:
            if ident_lower in (s.get("name_en") or "").lower():
                return s
            if ident_lower in (s.get("name_ta") or "").lower():
                return s
        return None


db_repo = SchemeRepository(SUPABASE_URL, SUPABASE_KEY)

# ---------------------------------------------------------------------------
# 4. Tool Declarations (Strict Enum Schema + NON_BLOCKING Live API Config)
# ---------------------------------------------------------------------------
SEARCH_SCHEMES_DECLARATION = {
    "name": "search_schemes",
    "description": (
        "Searches Tamil Nadu welfare schemes using either explicit topic keywords (ONLY when caller names "
        "a concrete scheme or specific activity/benefit) or caller demographic metadata (gender, age, "
        "marital_status, location_type, income, community) for progressive narrowing."
    ),
    "behavior": "NON_BLOCKING",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "ONLY use when caller names a specific scheme or concrete topic (e.g. 'newborn baby gold ring "
                    "hospital thanga modhiram', 'goat rearing', 'livestock cows goats', 'sewing machine', 'college "
                    "scholarship', 'business loan'). Leave EMPTY when caller speaks vaguely (e.g. 'not working', "
                    "'any help', 'some scheme')."
                ),
            },
            "age": {
                "type": "integer",
                "description": "Age of the beneficiary in years.",
            },
            "gender": {
                "type": "string",
                "enum": ["female", "male", "transgender"],
                "description": "Gender of the beneficiary.",
            },
            "marital_status": {
                "type": "string",
                "enum": ["single", "married", "widow", "deserted", "destitute"],
                "description": "Marital or family situation of the beneficiary.",
            },
            "income": {
                "type": "integer",
                "description": "Annual family income in Indian Rupees (e.g., 72000, 250000).",
            },
            "community": {
                "type": "string",
                "enum": ["sc", "st", "scc", "bc", "mbc", "fc"],
                "description": "Community/caste category if mentioned.",
            },
            "location_type": {
                "type": "string",
                "enum": ["rural", "urban"],
                "description": "Set to 'rural' for village/gramam/panchayat residents, or 'urban' for town/city.",
            },
            "wants_application_steps": {
                "type": "boolean",
                "description": "Set true if the caller explicitly asked how to apply or what documents are needed.",
            },
        },
    },
}

GET_SCHEME_DETAILS_DECLARATION = {
    "name": "get_scheme_details",
    "description": (
        "Retrieves full application procedure, required documents, portal URL, and officer contact "
        "for ONE chosen scheme by ID or name."
    ),
    "behavior": "NON_BLOCKING",
    "parameters": {
        "type": "object",
        "properties": {
            "scheme_identifier": {
                "type": "string",
                "description": "Scheme UUID or exact scheme English/Tamil name.",
            }
        },
        "required": ["scheme_identifier"],
    },
}


def _format_full_details(scheme: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "benefits": scheme.get("benefits_en"),
        "prerequisite_summary_en": scheme.get("prerequisite_summary_en"),
        "application_procedure": scheme.get("application_procedure_en"),
        "required_documents_ta": scheme.get("required_documents_ta"),
        "required_documents_en": scheme.get("required_documents_en"),
        "portal_url": (scheme.get("portal_url") or "").replace("https://", "").replace("http://", "").rstrip("/"),
        "helpline": scheme.get("helpline"),
        "officer_contact": scheme.get("officer_contact_ta") or scheme.get("officer_contact_en"),
    }


def _is_dominant_direct_hit(matches: List[Dict[str, Any]], has_query: bool) -> bool:
    if len(matches) == 1:
        return True
    if not has_query or len(matches) < 2:
        return False
    top = matches[0]
    second = matches[1]
    top_trgm = float(top.get("trgm_similarity") or 0.0)
    second_trgm = float(second.get("trgm_similarity") or 0.0)
    second_fts = float(second.get("fts_rank") or 0.0)
    top_sem = float(top.get("semantic_similarity") or 0.0)
    second_sem = float(second.get("semantic_similarity") or 0.0)
    top_hybrid = float(top.get("_hybrid_score") or 0.0)
    second_hybrid = float(second.get("_hybrid_score") or 0.0)

    # Don't collapse into 1 scheme if #2 is also a strong lexical/semantic match (e.g. multiple business loan schemes)
    if (top_hybrid - second_hybrid) >= 0.08 and second_trgm < 0.45 and second_fts < 0.5:
        return True
    if top_trgm >= 0.70 and second_trgm < 0.45 and second_sem < 0.65:
        return True
    if top_sem >= 0.70 and (top_sem - second_sem) >= 0.04 and second_fts < 0.5:
        return True
    return False


def _compute_missing_splits(matches: List[Dict[str, Any]], args: Dict[str, Any]) -> List[str]:
    missing = []
    categories = {m.get("category") for m in matches if m.get("category")}
    if len(categories) > 1:
        missing.append("category_preference (which area of support they want, to pass into query next turn)")
    if not args.get("location_type") and any("rural" in (m.get("location_type") or []) for m in matches):
        missing.append("location_type (village/gramam vs town)")
    if not args.get("marital_status") and any("any" not in (m.get("marital_status") or ["any"]) for m in matches):
        missing.append("marital_status (widow/deserted/single/married)")
    if args.get("age") is None and any(m.get("min_age") or m.get("max_age") for m in matches):
        missing.append("age")
    if args.get("income") is None and any(m.get("max_income") is not None for m in matches):
        missing.append("income (annual family income)")
    return missing


async def execute_tool(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Executes tool lookups with 3-tier Progressive Disclosure."""
    if tool_name == "search_schemes":
        matches, has_query = await db_repo.search_schemes_hybrid(
            query=args.get("query"),
            age=args.get("age"),
            gender=args.get("gender"),
            marital_status=args.get("marital_status"),
            income=args.get("income"),
            community=args.get("community"),
            location_type=args.get("location_type"),
            category=None,
        )

        total_found = len(matches)
        if total_found == 0:
            return {
                "count": 0,
                "mode": "no_match",
                "message": (
                    "No schemes matched. If you searched with narrow keywords, "
                    "retry once with simpler English keywords or fewer filters before telling the caller none match."
                ),
            }

        # Tier 1: Clear Single / Dominant Topic Hit -> Return full scheme immediately
        if _is_dominant_direct_hit(matches, has_query):
            scheme = matches[0]
            result_obj: Dict[str, Any] = {
                "count": 1,
                "mode": "direct_hit",
                "scheme": {
                    "id": str(scheme.get("id")),
                    "name_en": scheme.get("name_en"),
                    "name_ta": scheme.get("name_ta"),
                    "category": scheme.get("category"),
                    "brief_benefit_en": scheme.get("brief_benefit_en"),
                    "prerequisite_summary_en": scheme.get("prerequisite_summary_en"),
                    "preloaded_details": _format_full_details(scheme),
                },
            }
            if len(matches) > 1:
                result_obj["other_related_matches"] = [
                    {
                        "id": str(m.get("id")),
                        "name_en": m.get("name_en"),
                        "brief_benefit_en": m.get("brief_benefit_en"),
                    }
                    for m in matches[1:3]
                ]
            return result_obj

        # Tier 2: Too Many Matches (or pure metadata search missing key demographics) -> Ask first, DO NOT dump schemes
        needs_demographics = (
            not has_query
            and total_found > 3
            and args.get("age") is None
            and args.get("marital_status") is None
            and args.get("income") is None
        )
        if total_found > 8 or needs_demographics:
            category_counts = dict(Counter(m.get("category") or "general" for m in matches))
            missing_splits = _compute_missing_splits(matches, args)
            return {
                "count": total_found,
                "mode": "needs_narrowing",
                "category_breakdown": category_counts,
                "missing_filters_that_split_results": missing_splits,
                "instruction": (
                    f"{total_found} schemes match right now. Do NOT pitch specific scheme benefits yet, and do NOT just say 'many schemes exist' vaguely. "
                    "Name 2 to 3 concrete relevant areas from category_breakdown in simple spoken Tamil (or ask one missing demographic like age / family status) "
                    "and leave the door open so the caller can tell you what kind of help they want."
                ),
            }

        # Tier 3: Shortlist (2 to 8 matches) -> Compact benefit + prerequisite cards
        cards = [
            {
                "id": str(s.get("id")),
                "name_en": s.get("name_en"),
                "name_ta": s.get("name_ta"),
                "category": s.get("category"),
                "brief_benefit_en": s.get("brief_benefit_en"),
                "prerequisite_summary_en": s.get("prerequisite_summary_en"),
            }
            for s in matches[:8]
        ]
        return {
            "count": len(cards),
            "mode": "shortlist",
            "schemes": cards,
            "instruction": (
                "Summarize up to 3 relevant benefits naturally in simple spoken Tamil (benefit-first, weaving any "
                "prerequisite_summary_en catch casually into the same sentence). Make clear other options may also exist if "
                "these don't fit, and ask which one they want full steps for."
            ),
        }

    elif tool_name == "get_scheme_details":
        ident = str(
            args.get("scheme_identifier") or args.get("scheme_name") or args.get("name") or args.get("query") or ""
        ).strip()
        scheme = db_repo.get_scheme_by_id_or_name(ident)
        if not scheme:
            return {"error": f"Scheme '{ident}' not found in database."}

        return {
            "id": str(scheme.get("id")),
            "name_en": scheme.get("name_en"),
            "name_ta": scheme.get("name_ta"),
            "category": scheme.get("category"),
            **_format_full_details(scheme),
        }

    return {"error": f"Unknown tool: {tool_name}"}


# ---------------------------------------------------------------------------
# 5. FastAPI App Lifecycle & Routes
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Ungal Vijay v4 Backend...")
    await db_repo.warm_up_cache()
    yield
    logger.info("Ungal Vijay v4 Backend shutdown.")


app = FastAPI(title="Ungal Vijay v4 (Hybrid Voice Retrieval)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "version": "v4.0",
        "cached_schemes": len(db_repo.cached_schemes),
        "model": GEMINI_LIVE_MODEL,
        "voice": GEMINI_LIVE_VOICE,
        "language_code": GEMINI_LIVE_LANGUAGE,
        "temperature": GEMINI_LIVE_TEMPERATURE,
    }


@app.post("/api/token")
async def create_ephemeral_token():
    """Generates a constrained ephemeral token locking model, voice, prompt, and tools server-side."""
    global ai_client, embed_client
    if not ai_client:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key:
            ai_client = genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1alpha"))
            embed_client = genai.Client(api_key=key)
        else:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is not configured on the backend server.",
            )

    try:
        now = datetime.datetime.now(tz=datetime.timezone.utc)
        expire_time = now + datetime.timedelta(minutes=30)

        token_constraints = {
            "model": f"models/{GEMINI_LIVE_MODEL}",
            "config": {
                "response_modalities": ["AUDIO"],
                "temperature": GEMINI_LIVE_TEMPERATURE,
                "speech_config": {
                    "language_code": GEMINI_LIVE_LANGUAGE,
                    "voice_config": {
                        "prebuilt_voice_config": {"voice_name": GEMINI_LIVE_VOICE}
                    },
                },
                "system_instruction": SYSTEM_PROMPT,
                "tools": [
                    {
                        "function_declarations": [
                            SEARCH_SCHEMES_DECLARATION,
                            GET_SCHEME_DETAILS_DECLARATION,
                        ]
                    }
                ],
                "input_audio_transcription": {},
                "output_audio_transcription": {},
            },
        }

        token = await asyncio.to_thread(
            lambda: ai_client.auth_tokens.create(
                config={
                    "uses": 1,
                    "expire_time": expire_time.isoformat(),
                    "new_session_expire_time": (now + datetime.timedelta(minutes=5)).isoformat(),
                    "live_connect_constraints": token_constraints,
                    "lock_additional_fields": [],
                    "http_options": {"api_version": "v1alpha"},
                }
            )
        )
        return {
            "token": token.name,
            "expires_at": expire_time.isoformat(),
        }
    except Exception as e:
        logger.error(f"Error generating ephemeral token: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate ephemeral token: {str(e)}")


@app.get("/api/config")
async def get_client_config():
    """Returns runtime model configuration and tool schemas for client setup."""
    return {
        "model": GEMINI_LIVE_MODEL,
        "voice": GEMINI_LIVE_VOICE,
        "language_code": GEMINI_LIVE_LANGUAGE,
        "temperature": GEMINI_LIVE_TEMPERATURE,
        "system_instruction": SYSTEM_PROMPT,
        "tools": [SEARCH_SCHEMES_DECLARATION, GET_SCHEME_DETAILS_DECLARATION],
        "greeting": OPENING_GREETING,
    }


@app.post("/api/search_schemes")
async def api_search_schemes(request: Request):
    """Backend execution endpoint for Gemini function call: search_schemes."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    return await execute_tool("search_schemes", body)


@app.post("/api/get_scheme_details")
async def api_get_scheme_details(request: Request):
    """Backend execution endpoint for Gemini function call: get_scheme_details."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    return await execute_tool("get_scheme_details", body)


# ---------------------------------------------------------------------------
# 6. Static Files & Frontend Serving
# ---------------------------------------------------------------------------
frontend_candidates = [
    os.environ.get("FRONTEND_DIR"),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "frontend")),
    os.path.abspath(os.path.join(os.getcwd(), "frontend")),
]
frontend_dir = None
for candidate in frontend_candidates:
    if candidate and os.path.exists(candidate) and os.path.isdir(candidate):
        frontend_dir = candidate
        break

if frontend_dir:
    logger.info(f"Serving frontend assets from: {frontend_dir}")

    img_dir = os.path.join(frontend_dir, "img")
    if os.path.exists(img_dir):
        app.mount("/img", StaticFiles(directory=img_dir), name="img")
        app.mount("/frontend/img", StaticFiles(directory=img_dir), name="frontend_img")

    processors_dir = os.path.join(frontend_dir, "audio-processors")
    if os.path.exists(processors_dir):
        app.mount("/audio-processors", StaticFiles(directory=processors_dir), name="processors")
        app.mount("/frontend/audio-processors", StaticFiles(directory=processors_dir), name="frontend_processors")

    @app.get("/")
    async def serve_index():
        index_file = os.path.join(frontend_dir, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return JSONResponse({"message": "Frontend index.html not found"}, status_code=404)

    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend_root")
else:
    logger.warning("No frontend directory found. Serving API endpoints only.")

if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting Ungal Vijay v4 on http://{HOST}:{PORT}")
    uvicorn.run("app:app", host=HOST, port=PORT, reload=False)

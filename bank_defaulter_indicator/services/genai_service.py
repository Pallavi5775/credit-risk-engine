"""GenAI analyst service — calls Ollama (local LLM) for credit risk explanations."""

import hashlib
import json
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "tinyllama"


def generate_analysis(scoring_result: dict) -> str:
    """Send scoring results to Ollama and return the LLM's analysis."""

    sig = json.dumps(scoring_result, sort_keys=True, default=str)
    loan_code = "LN-" + hashlib.md5(sig.encode()).hexdigest()[:8].upper()
    borrower = scoring_result.get("borrower_name", "Borrower")

    prompt = f"""Fill in the [COMMENT] placeholders below with short, plain-English explanations (5-10 words each). Do NOT change the numbers. Do NOT add new sections, acronyms, or tables. Output ONLY the completed memo.

## Risk Memo for Loan to {borrower} (Loan Code {loan_code})

### Verdict
Decision: {scoring_result.get('decision')} | Risk Grade: {scoring_result.get('risk_grade')}
PD of {scoring_result.get('pd', 0):.2%} means [COMMENT on whether this is safe or risky].

### Risk Factors
- PD: {scoring_result.get('pd', 0):.2%} — [COMMENT]
- LGD: {scoring_result.get('lgd', 0):.2%} — [COMMENT]
- EAD: ${scoring_result.get('ead', 0):,.0f} — [COMMENT]
- ECL: ${scoring_result.get('ecl', 0):,.0f} ({scoring_result.get('ecl_ratio', 0):.2%} of exposure) — [COMMENT]
- Stressed PD: {scoring_result.get('stressed_pd', 0):.2%} — [COMMENT]
- Stressed ECL: ${scoring_result.get('stressed_ecl', 0):,.0f} — [COMMENT]
- DTI Ratio: {scoring_result.get('dti_ratio', 0):.2%} — [COMMENT]
- Credit Score: {scoring_result.get('credit_score', 0)} — [COMMENT]
- Suggested Rate: {scoring_result.get('suggested_rate', 0):.2%}

### Action
[One sentence: approve, decline, or approve with conditions and why.]

### Suggested Follow-up Questions
_Use these to dig deeper into the analysis:_
1. [A specific question about the most concerning risk factor in this loan]
2. [A specific question about what the borrower could change to improve the outcome]
3. [A specific question about how this loan performs under stress]"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.RequestException as exc:
        return f"GenAI analysis unavailable: {exc}"


def ask_followup(question: str, scoring_result: dict, previous_analysis: str,
                 chat_history: list = None) -> str:
    """Answer a follow-up question using full conversation history."""

    # Build conversation history block
    history_block = ""
    if chat_history:
        history_block = "\nConversation so far:\n"
        for turn in chat_history:
            history_block += f"User: {turn['question']}\nAnalyst: {turn['answer']}\n\n"

    prompt = f"""You are a senior credit risk analyst. STRICT FORMAT for internal bank staff:

- Use only bullet points (no paragraphs)
- Each bullet: one fact, metric, or risk factor
- Reference loan data numbers where relevant
- No customer-facing language, only internal rationale
- End with: 'Suggested follow-up question: ...' (in English, relevant for bank staff)

Loan Data:
- Decision: {scoring_result.get('decision')} | Risk Grade: {scoring_result.get('risk_grade')}
- PD: {scoring_result.get('pd', 0):.2%} | LGD: {scoring_result.get('lgd', 0):.2%} | EAD: ${scoring_result.get('ead', 0):,.0f}
- ECL: ${scoring_result.get('ecl', 0):,.0f} ({scoring_result.get('ecl_ratio', 0):.2%} of exposure)
- Stressed PD: {scoring_result.get('stressed_pd', 0):.2%} | Stressed ECL: ${scoring_result.get('stressed_ecl', 0):,.0f}
- Suggested Rate: {scoring_result.get('suggested_rate', 0):.2%}

Initial Analysis:
{previous_analysis}
{history_block}
Question: {question}

Answer:"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.RequestException as exc:
        return f"Could not get answer: {exc}"

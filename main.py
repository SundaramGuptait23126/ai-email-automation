"""
Production FastAPI Web Service for AI Email Automation.
Deployable on Render.com, Railway, or any Cloud Provider.

Endpoints:
- GET  /                  : Health Check & System Status
- POST /api/triage        : Analyzes raw email text and generates Triage + Professional Reply
- POST /api/process-inbox : Triggers Gmail inbox scan & auto-replies
"""

import os
import sys
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.email_engine import EmailAutomationEngine

# Initialize FastAPI App
app = FastAPI(
    title="AI Email Automation API",
    description="Autonomous Multi-Sector Email Triage and Professional Drafting Engine",
    version="1.0.0"
)

# Enable CORS for external dashboards / webhooks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Record server startup timestamp to filter out older unread emails
SERVER_START_TIME = int(time.time())

# Lazy-load engine on startup
engine: Optional[EmailAutomationEngine] = None

@app.on_event("startup")
def startup_event():
    global engine
    print("🚀 Initializing AI Email Automation Engine...")
    engine = EmailAutomationEngine()
    print("✅ Engine ready for requests!")


# ------------------------------------------------------------------------------
# Request & Response Schemas
# ------------------------------------------------------------------------------
class EmailTriageRequest(BaseModel):
    from_email: str = Field(..., example="aman.verma@college.edu")
    subject: str = Field(..., example="Application for AI/ML Intern position")
    body: str = Field(..., example="Hi Hiring Team, I am a 3rd year CS student passionate about PyTorch and NLP. Please find my resume attached.")
    temperature: float = Field(0.2, ge=0.0, le=1.0)

class TriageMetadata(BaseModel):
    category: str
    priority: str
    sentiment: str
    requires_human_approval: bool
    action_items: List[str] = []
    candidate_details: Optional[Dict[str, Any]] = None

class EmailTriageResponse(BaseModel):
    engine: str
    sender: str
    subject: str
    triage: TriageMetadata
    draft_reply: str
    raw_generation: Optional[str] = None


class GenerateOtpRequest(BaseModel):
    recipientEmail: str = Field(..., example="user@example.com")
    purpose: Optional[str] = "Video Call Login Verification"
    temperature: Optional[float] = 0.4


class GenerateOtpResponse(BaseModel):
    success: bool
    otpCode: str
    recipient: str
    subject: str
    message: str


class SendOtpMailRequest(BaseModel):
    recipientEmail: str
    otpCode: str
    purpose: Optional[str] = "Video Call Login Verification"


class SendCustomMailRequest(BaseModel):
    recipientEmail: str
    subject: str
    body: str
    htmlBody: Optional[str] = None


# Helper to locate secret files across Local and Cloud (Render /etc/secrets)
def resolve_secret_file(filename: str) -> Optional[Path]:
    """Finds a secret file either in PROJECT_ROOT, Render /etc/secrets, or env vars."""
    custom_env = os.environ.get(filename.upper().replace(".", "_") + "_PATH")
    candidates = [
        Path(custom_env) if custom_env else None,
        PROJECT_ROOT / filename,
        Path("/etc/secrets") / filename,
        Path.home() / ".credentials" / filename
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate

    # Recursive check in /etc/secrets (handles Kubernetes / Render symlinks & subdirs)
    secrets_dir = Path("/etc/secrets")
    if secrets_dir.exists():
        for p in secrets_dir.rglob("*"):
            if p.is_file() and (p.name.lower() == filename.lower() or p.name.lower().endswith(filename.lower())):
                return p

    return None

# ------------------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------------------
@app.get("/")
def health_check():
    global engine
    engine_name = "Not Loaded"
    if engine:
        if engine.use_ollama:
            engine_name = f"Ollama ({engine.model_name})"
        elif engine.model:
            param_m = sum(p.numel() for p in engine.model.parameters()) / 1e6
            engine_name = f"Local Custom PyTorch SLM ({param_m:.2f}M)"
        else:
            engine_name = "Local Custom PyTorch SLM"

    token_path = resolve_secret_file("token.json")
    creds_path = resolve_secret_file("credentials.json")
    has_token_env = bool(os.environ.get("GMAIL_TOKEN_JSON"))

    # Diagnostic checks for Render environment & files
    secrets_dir = Path("/etc/secrets")
    found_secrets = []
    if secrets_dir.exists():
        for root, dirs, files in os.walk(str(secrets_dir)):
            for f in files:
                found_secrets.append(str(Path(root) / f))
    relevant_envs = [k for k in os.environ.keys() if any(w in k.lower() for w in ["token", "cred", "gmail", "secret"])]

    return {
        "status": "online",
        "service": "AI Email Automation Backend",
        "active_engine": engine_name,
        "checkpoint_exists": (PROJECT_ROOT / "checkpoints" / "best_email_slm.pt").exists(),
        "gmail_configured": (token_path is not None) or (creds_path is not None) or has_token_env,
        "token_location": str(token_path) if token_path else ("env:GMAIL_TOKEN_JSON" if has_token_env else None),
        "found_secrets_in_etc": found_secrets,
        "matching_env_keys": relevant_envs
    }


@app.post("/api/triage", response_model=EmailTriageResponse)
def triage_email(req: EmailTriageRequest):
    """
    Analyzes an incoming email and returns structured categorization,
    priority, sentiment, action items, and a ready-to-send draft response.
    """
    global engine
    if not engine:
        raise HTTPException(status_code=503, detail="AI Engine is still initializing. Please retry in a few seconds.")

    try:
        result = engine.process_email(
            from_email=req.from_email,
            subject=req.subject,
            body=req.body,
            temperature=req.temperature
        )

        parsed = result.get("parsed", {})
        triage_data = parsed.get("triage", {})
        draft = parsed.get("draft_reply", "")

        return EmailTriageResponse(
            engine=result.get("engine", "AI Engine"),
            sender=req.from_email,
            subject=req.subject,
            triage=TriageMetadata(
                category=triage_data.get("category", "General Inquiry"),
                priority=str(triage_data.get("priority", "MEDIUM")).upper(),
                sentiment=triage_data.get("sentiment", "Neutral"),
                requires_human_approval=triage_data.get("requires_human_approval", False),
                action_items=triage_data.get("action_items", []),
                candidate_details=triage_data.get("candidate_details")
            ),
            draft_reply=draft,
            raw_generation=result.get("raw_generation")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


import pymysql

# Aiven MySQL database helper
AIVEN_MYSQL_HOST = os.environ.get("MYSQL_HOST", "apni-gaadi-hari-5958.g.aivencloud.com")
AIVEN_MYSQL_PORT = int(os.environ.get("MYSQL_PORT", 11832))
AIVEN_MYSQL_USER = os.environ.get("MYSQL_USER", "avnadmin")
AIVEN_MYSQL_PASS = os.environ.get("MYSQL_PASSWORD", "")
AIVEN_MYSQL_DB = os.environ.get("MYSQL_DATABASE", "defaultdb")

def save_otp_to_aiven_mysql(email: str, otp_code: str, expiry_timestamp: int):
    """Saves the generated OTP and expiry into Aiven MySQL database."""
    try:
        conn = pymysql.connect(
            host=AIVEN_MYSQL_HOST,
            port=AIVEN_MYSQL_PORT,
            user=AIVEN_MYSQL_USER,
            password=AIVEN_MYSQL_PASS,
            database=AIVEN_MYSQL_DB,
            ssl={"ssl": True},
            connect_timeout=5
        )
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS otps (
                    email VARCHAR(255) PRIMARY KEY,
                    otp VARCHAR(10) NOT NULL,
                    expires_at BIGINT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                INSERT INTO otps (email, otp, expires_at)
                VALUES (%s, %s, %s)
                ON DUPLICATE KEY UPDATE otp = VALUES(otp), expires_at = VALUES(expires_at)
            """, (email.lower().strip(), otp_code.strip(), expiry_timestamp))
            conn.commit()
        conn.close()
        print(f"✅ [AIVEN-MYSQL] OTP {otp_code} for {email} saved to Aiven cloud database.")
    except Exception as e:
        print(f"⚠️ [AIVEN-MYSQL] Could not save to MySQL (service may be rebuilding): {e}")


@app.post("/api/slm/generate-and-send-otp", response_model=GenerateOtpResponse)
def api_generate_and_send_otp(req: GenerateOtpRequest):
    """
    1. Generates a secure 6-digit OTP passcode.
    2. Stores the OTP in Aiven MySQL cloud database.
    3. Prompts the SLM to craft a personalized, professional security verification email.
    4. Dispatches the email directly to the recipient via Gmail API.
    5. Returns the generated OTP code back to the caller (Auth Service).
    """
    global engine
    if not engine:
        raise HTTPException(status_code=503, detail="AI SLM Engine is still initializing. Please retry in a few seconds.")

    try:
        otp_data = engine.generate_otp_email(
            recipient_email=req.recipientEmail,
            purpose=req.purpose or "Video Call Login Verification",
            temperature=req.temperature or 0.4
        )

        otp_code = otp_data["otp"]
        expiry_epoch = int(time.time() * 1000) + (5 * 60 * 1000) # 5 minutes ms

        # 1. Save directly into Aiven MySQL database
        save_otp_to_aiven_mysql(req.recipientEmail, otp_code, expiry_epoch)

        # 2. Dispatch via Gmail API
        import gmail_automation
        service = gmail_automation.get_gmail_service()
        gmail_automation.send_direct_email(
            service=service,
            recipient_email=req.recipientEmail,
            subject=otp_data["subject"],
            raw_body_text=otp_data["body"]
        )

        return GenerateOtpResponse(
            success=True,
            otpCode=otp_code,
            recipient=req.recipientEmail,
            subject=otp_data["subject"],
            message=f"OTP successfully generated by SLM, saved to Aiven DB, and emailed to {req.recipientEmail}"
        )
    except Exception as e:
        print(f"❌ Error during SLM OTP generation & delivery: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/slm/send-mail")
def api_send_mail(req: SendOtpMailRequest):
    """Fallback endpoint when OTP is pre-generated and needs to be formatted and sent by SLM."""
    try:
        email_subject = f"Your AppiTrip Verification Code: {req.otpCode}"
        user_email = req.recipientEmail.strip()

        email_content = (
            f"Dear {user_email},\n\n"
            f"You requested access for: {req.purpose}.\n\n"
            f"Your one-time verification passcode (OTP) is:\n\n"
            f"  {req.otpCode}\n\n"
            f"This code will expire in 5 minutes for your security. Please do not share this code with anyone.\n\n"
            f"If you did not initiate this request, please disregard this email.\n\n"
            f"Best regards,\n"
            f"AppiTrip Security & Authentication Team"
        )

        import gmail_automation
        service = gmail_automation.get_gmail_service()
        gmail_automation.send_direct_email(
            service=service,
            recipient_email=req.recipientEmail,
            subject=email_subject,
            raw_body_text=email_content
        )
        return {
            "success": True,
            "message": f"SLM verification email dispatched to {req.recipientEmail}",
            "recipient": req.recipientEmail
        }
    except Exception as e:
        print(f"❌ Error during mail delivery: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/mail/send")
def api_send_custom_mail(req: SendCustomMailRequest):
    """Send transactional emails such as AppiTrip booking confirmation vouchers."""
    try:
        import gmail_automation
        service = gmail_automation.get_gmail_service()
        gmail_automation.send_direct_email(
            service=service,
            recipient_email=req.recipientEmail,
            subject=req.subject,
            raw_body_text=req.body,
            html_body=req.htmlBody
        )
        return {"success": True, "recipient": req.recipientEmail}
    except Exception as e:
        print(f"❌ Error during booking mail delivery: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Global tracker for background inbox scans
latest_scan_status: Dict[str, Any] = {
    "status": "idle",
    "last_run": None,
    "emails_processed": 0,
    "last_message": "Ready to scan. Trigger via POST /api/process-inbox"
}


@app.get("/api/scan-status")
def get_scan_status():
    """
    Returns the latest inbox scan status, timestamp, and number of processed emails.
    """
    return latest_scan_status


@app.api_route("/api/process-inbox", methods=["GET", "POST"])
def trigger_inbox_processing(background_tasks: BackgroundTasks):
    """
    Triggers an inbox scan via Gmail API in the background to auto-reply to unread emails.
    """
    token_path = resolve_secret_file("token.json")
    creds_path = resolve_secret_file("credentials.json")
    has_token_env = bool(os.environ.get("GMAIL_TOKEN_JSON"))

    if not token_path and not creds_path and not has_token_env:
        raise HTTPException(
            status_code=400,
            detail="Gmail credentials (token.json) not found on server (/etc/secrets/token.json or local). Please configure Gmail authentication first."
        )

    def run_gmail_worker():
        global latest_scan_status
        latest_scan_status["status"] = "running"
        latest_scan_status["last_run"] = datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
        latest_scan_status["last_message"] = "Inbox scan currently in progress..."

        try:
            import gmail_automation
            service = gmail_automation.get_gmail_service()
            label_id = gmail_automation.get_or_create_label(service, "AI-Replied")
            bot_start = int(os.environ.get("BOT_START_TIMESTAMP", SERVER_START_TIME))
            count = gmail_automation.process_inbox(service, engine, label_id, bot_start)
            
            latest_scan_status["status"] = "completed"
            latest_scan_status["emails_processed"] = count
            latest_scan_status["last_message"] = f"Processed and replied to {count} email(s)."
            print(f"✅ Background inbox scan complete. Processed {count} email(s).")
        except Exception as e:
            latest_scan_status["status"] = "failed"
            latest_scan_status["last_message"] = f"Error: {str(e)}"
            print(f"❌ Error during background inbox processing: {e}")

    background_tasks.add_task(run_gmail_worker)
    return {
        "message": "Inbox scan scheduled in background task.",
        "status_check_url": "/api/scan-status"
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)

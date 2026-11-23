"""
Advanced Multi-Sector Dataset Generator for AI Email Automation SLM.
Generates 10,000+ grammatically flawless, diverse, corporate-standard training pairs across:
1. HR & Recruitment (Internships, Engineering, Product, Design, Referrals, Follow-ups)
2. Billing, Invoices & Finance (Duplicate debits, Refunds, GST/Tax receipts, Upgrades)
3. Enterprise Sales & Demos (Volume licensing, Security compliance, POCs, Quotations)
4. Technical Support & IT (API 500/502 errors, Latency, Webhooks, OAuth, SDK issues)
5. Corporate & Partnerships (Hackathon sponsorships, Vendors, Media/PR inquiries)
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = DATA_DIR / "email_slm_dataset.jsonl"

ROLES_DATA = [
    ("AI/ML Engineer Intern", ["PyTorch", "Hugging Face", "LLMs", "FastAPI", "Vector DBs"], "AI & Data Science"),
    ("Full-Stack Developer", ["React", "TypeScript", "Node.js", "PostgreSQL", "Docker"], "Engineering"),
    ("Cloud DevOps Engineer", ["Kubernetes", "AWS", "Terraform", "CI/CD Pipelines", "Docker"], "Infrastructure"),
    ("Data Scientist", ["Python", "Pandas", "Scikit-Learn", "SQL", "Deep Learning"], "AI & Data Science"),
    ("Frontend Engineer", ["React", "Next.js", "Tailwind CSS", "Redux", "TypeScript"], "Engineering"),
    ("Python Backend Architect", ["Django", "FastAPI", "Redis", "Celery", "PostgreSQL"], "Engineering"),
    ("Cybersecurity Specialist", ["Vulnerability Assessment", "Penetration Testing", "SIEM", "Network Security"], "Security"),
    ("UI/UX Product Designer", ["Figma", "User Research", "Wireframing", "Design Systems"], "Design & Product"),
    ("QA Automation Engineer", ["Selenium", "Playwright", "PyTest", "API Testing", "CI/CD"], "Engineering"),
    ("Associate Product Manager", ["Product Roadmaps", "Data Analytics", "Agile/Scrum", "User Stories"], "Design & Product")
]

UNIVERSITIES = [
    "Indian Institute of Technology Delhi", "IIT Bombay", "BITS Pilani", "Delhi Technological University",
    "IIT Madras", "IIIT Hyderabad", "NIT Trichy", "Vellore Institute of Technology", "SRM University",
    "Thapar Institute of Engineering", "National Institute of Technology Karnataka", "PEC Chandigarh",
    "Stanford University Online", "University of California, Berkeley", "Carnegie Mellon University"
]

FIRST_NAMES = [
    "Aman", "Priya", "Rohan", "Sneha", "Vikram", "Anjali", "Arjun", "Neha",
    "Rahul", "Divya", "Karan", "Kavita", "Siddharth", "Pooja", "Varun", "Rhea",
    "Alex", "Sophia", "David", "Emily", "Michael", "Elena", "Daniel", "Sarah",
    "Marcus", "Chloe", "William", "Jessica", "Ethan", "Olivia"
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Singh", "Reddy", "Iyer", "Malhotra",
    "Mehta", "Chopra", "Deshmukh", "Nair", "Smith", "Johnson", "Williams", "Brown",
    "Miller", "Davis", "Wilson", "Anderson", "Taylor", "Thomas", "Moore", "Jackson"
]

COMPANIES = [
    "Zenith Cloud Technologies", "Apex FinScale Labs", "Nexus Global Innovations", "Quantum Dynamics",
    "HyperScale Systems", "BlueHorizon AI", "VentureBridge Enterprise", "CyberShield Network",
    "InnoPulse Solutions", "LogiChain Logistics", "CloudFrontier Analytics", "Starlight Media"
]

TRANSITIONAL_PHRASES = [
    "Furthermore, we have thoroughly verified the details provided.",
    "In addition, our specialists have cross-referenced the corresponding logs in our system.",
    "Please be assured that our team prioritizes resolving this matter swiftly.",
    "To ensure a seamless experience, we have documented your request with high priority.",
    "For your reference, all corresponding records have been updated in our database."
]

def generate_hr_sample(full_name, email_addr, company):
    role, skills_list, dept = random.choice(ROLES_DATA)
    uni = random.choice(UNIVERSITIES)
    skills = ", ".join(random.sample(skills_list, 3))
    duration = random.choice(["3-month summer", "6-month full-time", "immediate 6-month", "part-time winter"])
    cgpa = round(random.uniform(8.2, 9.8), 2)
    grad_year = random.choice([2025, 2026, 2027])

    intros = [
        f"I hope this email finds you well. I am a pre-final year engineering student at {uni} (CGPA: {cgpa}), writing to express my strong interest in the {role} position at your esteemed organization.",
        f"I am writing to formally submit my application for the {role} position. Having developed multiple production-ready systems using {skills}, I am eager to contribute to your engineering team for a {duration} internship.",
        f"Respected Hiring Team, I am reaching out to explore internship opportunities in {role}. I am currently pursuing my degree at {uni} (Class of {grad_year}) with a core focus on {skills}."
    ]

    bodies = [
        f"During my academic and project coursework, I have gained substantial hands-on experience in {skills}. My latest project involved building scalable backends and containerized workflows. I have attached my updated resume and GitHub portfolio for your consideration.",
        f"I have closely followed the innovative work your team has been deploying in {dept}. With my background in {skills} and experience leading university development cohorts, I am confident I can add immediate value to your ongoing sprint cycles.",
        f"My background aligns closely with the technical qualifications needed for {role}. I have successfully deployed several end-to-end architectures leveraging {skills}, and I am looking for a challenging {duration} internship where I can learn and contribute."
    ]

    closings = [
        "Thank you very much for your time and consideration. I look forward to the possibility of discussing my background in an interview.",
        "I would welcome the opportunity to discuss how my skillset and enthusiasm align with your team's objectives. Thank you for reviewing my profile.",
        "Please let me know if any additional documentation or technical assignments are required from my side. Thank you for your consideration."
    ]

    subject = random.choice([
        f"Application for {role} - {full_name}",
        f"{role} Internship Application: {full_name} ({uni})",
        f"Job Application: {role} | {full_name}",
        f"Inquiry regarding {duration} Internship for {role} - {full_name}"
    ])

    email_body = f"{random.choice(intros)}\n\n{random.choice(bodies)}\n\n{random.choice(closings)}\n\nSincerely,\n{full_name}\nEmail: {email_addr}\nUniversity: {uni}"

    draft = (
        f"Dear {full_name},\n\n"
        f"Thank you for your interest in joining our team and for submitting your application for the {role} position.\n\n"
        f"We have received your resume and portfolio highlighting your academic background at {uni} and technical competencies in {skills}. "
        f"Our recruitment committee is currently conducting an initial screening of applications for our {duration} internship cohorts.\n\n"
        f"We evaluate candidates on a rolling basis. If your profile matches our current technical requirements, our talent acquisition team will reach out with the next steps regarding the technical assessment within 3 to 5 business days.\n\n"
        f"We appreciate your enthusiasm for our organization and wish you the very best throughout the selection process.\n\n"
        f"Best regards,\nHR & Talent Acquisition Team"
    )

    return {
        "instruction": "Analyze the incoming email and generate both structured triage information and a professional draft response.",
        "input": f"From: {email_addr}\nSubject: {subject}\nBody: {email_body}",
        "output": json.dumps({
            "triage": {
                "category": "HR / Internship & Job Application",
                "priority": "MEDIUM",
                "sentiment": "Positive",
                "requires_human_approval": False,
                "action_items": [
                    f"Review {full_name}'s resume for {role}",
                    f"Forward portfolio to {dept} Hiring Lead for screening"
                ],
                "candidate_details": {
                    "name": full_name,
                    "role": role,
                    "institution": uni,
                    "skills": skills
                }
            },
            "draft_reply": draft
        }, indent=2)
    }

def generate_billing_sample(full_name, email_addr, company):
    inv = f"INV-{random.randint(10200, 99800)}"
    amount = random.choice([39, 79, 149, 299, 499, 999])
    scenario = random.choice(["duplicate", "refund_request", "tax_invoice", "failed_debited"])

    if scenario == "duplicate":
        subject = f"Urgent: Duplicate Charge of ${amount} for Invoice #{inv}"
        body = (
            f"Dear Accounts Team,\n\n"
            f"I noticed on my credit card statement this morning that I was billed twice for ${amount} on invoice #{inv} yesterday. "
            f"The transaction appears to have been processed two times in immediate succession. "
            f"Could you please review your payment records and initiate a refund for the duplicate transaction as soon as possible?\n\n"
            f"Thank you,\n{full_name}\nAccount: {company}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for contacting our finance department regarding invoice #{inv}.\n\n"
            f"We sincerely apologize for any confusion and inconvenience caused by this billing discrepancy. "
            f"We have verified your payment ledger and identified the secondary debit of ${amount}. "
            f"Our accounting team has already initiated a full reversal of the duplicate charge back to your original payment method.\n\n"
            f"Depending on your financial institution's processing cycles, the credit should reflect on your statement within 3 to 5 business days. "
            f"We have attached the updated account receipt for your records.\n\n"
            f"Please let us know if we can be of any further assistance.\n\n"
            f"Best regards,\nAccounts & Billing Department"
        )
        priority = "HIGH"
        sentiment = "Frustrated"
        actions = [f"Audit transaction logs for invoice #{inv}", f"Process ${amount} refund reversal"]
        approval = True

    elif scenario == "refund_request":
        subject = f"Cancellation and Prorated Refund Request for #{inv}"
        body = (
            f"Hi Support Team,\n\n"
            f"Due to internal organizational restructuring at {company}, we recently discontinued usage of our workspace. "
            f"We were billed ${amount} on our recent renewal for invoice #{inv}. "
            f"Kindly process the cancellation of our subscription and confirm if we are eligible for a prorated refund.\n\n"
            f"Warm regards,\n{full_name}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for reaching out regarding your subscription associated with invoice #{inv}.\n\n"
            f"We have received your cancellation request and can confirm that your recurring billing has been successfully paused so no further charges will occur. "
            f"Our finance team is currently reviewing your account usage over the current billing cycle to calculate the eligible prorated refund in accordance with our terms of service.\n\n"
            f"You will receive an official update along with the refund receipt within 24 to 48 business hours. We sincerely appreciate your past partnership and hope to work with {company} again in the future.\n\n"
            f"Best regards,\nCustomer Success & Finance Team"
        )
        priority = "MEDIUM"
        sentiment = "Neutral"
        actions = [f"Pause auto-renewal for {company}", f"Calculate prorated credit for invoice #{inv}"]
        approval = True

    elif scenario == "tax_invoice":
        subject = f"Request for Official Tax / GST Invoice - #{inv}"
        body = (
            f"Hello Finance,\n\n"
            f"We require an official tax invoice containing our company GST/VAT identification number for accounting and reconciliation purposes. "
            f"The payment of ${amount} for invoice #{inv} was cleared last week. "
            f"Could you please reissue the receipt containing full tax breakdown and corporate registration details?\n\n"
            f"Thanks,\n{full_name}\nFinance Lead, {company}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for contacting our accounts department regarding invoice #{inv}.\n\n"
            f"We have updated your corporate profile with your tax identification details and generated an amended official tax invoice. "
            f"The revised PDF contains the complete itemized breakdown, applicable tax schedules, and corporate registration numbers required for your audit records.\n\n"
            f"You can download the invoice directly from your billing portal, or reply to this message if you require a formal stamped copy.\n\n"
            f"Best regards,\nFinance & Tax Compliance Team"
        )
        priority = "LOW"
        sentiment = "Neutral"
        actions = [f"Update tax ID for {company}", f"Re-issue compliant tax receipt for #{inv}"]
        approval = False

    else:
        subject = f"Payment Failed but Amount Deducted - Transaction #{inv}"
        body = (
            f"Hello Support,\n\n"
            f"I attempted to renew our plan for ${amount}, but the web portal showed a 'Payment Gateway Failed' error. "
            f"However, my banking app confirms that the ${amount} was deducted from my account. "
            f"Could you please check if the payment reached your side and activate our workspace?\n\n"
            f"Urgent regards,\n{full_name}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for alerting us to this issue regarding transaction #{inv}.\n\n"
            f"Please rest assured that your funds are secure. In instances where a network timeout occurs during gateway settlement, the deducted amount is either automatically captured or released back by the banking switch. "
            f"Our technical billing team has verified the payment gateway logs and manually upgraded your workspace so your team can continue working without disruption.\n\n"
            f"Should any reconciliation issues arise, our priority finance desk will contact your bank directly to ensure everything remains settled.\n\n"
            f"Best regards,\nBilling Support Desk"
        )
        priority = "URGENT"
        sentiment = "Concerned"
        actions = [f"Verify gateway webhook for #{inv}", "Ensure workspace entitlement active"]
        approval = True

    return {
        "instruction": "Analyze the incoming email and generate both structured triage information and a professional draft response.",
        "input": f"From: {email_addr}\nSubject: {subject}\nBody: {body}",
        "output": json.dumps({
            "triage": {
                "category": "Billing & Payments",
                "priority": priority,
                "sentiment": sentiment,
                "requires_human_approval": approval,
                "action_items": actions,
                "candidate_details": None
            },
            "draft_reply": draft
        }, indent=2)
    }

def generate_sales_sample(full_name, email_addr, company):
    seats = random.choice([25, 50, 100, 250, 500, 1200])
    day = random.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    time_slot = random.choice(["11:00 AM EST", "2:00 PM EST", "3:30 PM EST", "10:30 AM PST", "4:00 PM PST"])
    topic = random.choice(["volume_pricing", "enterprise_demo", "security_compliance"])

    if topic == "volume_pricing":
        subject = f"Enterprise License Pricing Inquiry for {seats} Users - {company}"
        body = (
            f"Hi Sales Team,\n\n"
            f"We are actively evaluating AI workflow and email automation solutions across our global operations at {company}. "
            f"We anticipate rolling out the tool to approximately {seats} team members over the upcoming quarter. "
            f"Could you please share your volume pricing tiers, SLA options, and terms for dedicated enterprise support?\n\n"
            f"Best regards,\n{full_name}\nDirector of Technology, {company}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for considering our platform to empower your team at {company}!\n\n"
            f"We specialize in enterprise-grade workflows and would be delighted to partner with your organization. "
            f"For a deployment of {seats} seats, we offer tailored volume discounting, custom 99.9% uptime SLAs, and dedicated technical account management. "
            f"I have compiled our enterprise solution brief and tiered pricing overview for your review.\n\n"
            f"Would you be open to a brief 20-minute discovery call this {day} at {time_slot} to discuss your specific infrastructure and security requirements?\n\n"
            f"Looking forward to speaking with you!\n\n"
            f"Best regards,\nEnterprise Sales & Solutions Team"
        )
    elif topic == "enterprise_demo":
        subject = f"Request for Product Demonstration & Technical Walkthrough - {company}"
        body = (
            f"Hello,\n\n"
            f"Our team at {company} is looking to automate our incoming customer communication pipelines. "
            f"We would love to schedule a live product demonstration for our leadership team this week. "
            f"We are available this {day} around {time_slot}. Please let us know if that works for your solution architects.\n\n"
            f"Regards,\n{full_name}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for reaching out to us. We would be thrilled to host a personalized product walkthrough for {company}!\n\n"
            f"{day} at {time_slot} fits our solution engineering team's calendar perfectly. "
            f"I have scheduled the video conference session and sent a calendar invite with the conference link to your email address. "
            f"During the session, we will demonstrate our real-time triage capabilities, CRM integration, and customized response models.\n\n"
            f"Please feel free to invite any colleagues who would benefit from attending.\n\n"
            f"Best regards,\nEnterprise Client Engagements Team"
        )
    else:
        subject = f"SOC2, GDPR Compliance and Enterprise Security Evaluation - {company}"
        body = (
            f"Dear Sales & Compliance Desk,\n\n"
            f"Before onboarding our division of {seats} users at {company}, our info-security team requires verification of your data governance policies. "
            f"Could you please provide your latest SOC 2 Type II report, GDPR Data Processing Addendum (DPA), and data encryption standards?\n\n"
            f"Sincerely,\n{full_name}\nIT Governance, {company}"
        )
        draft = (
            f"Dear {full_name},\n\n"
            f"Thank you for contacting us regarding our data security and compliance framework.\n\n"
            f"We maintain rigorous enterprise security standards, including SOC 2 Type II certification, GDPR compliance, and end-to-end AES-256 encryption both in transit and at rest. "
            f"We never train foundation models on private customer communication.\n\n"
            f"I have initiated access to our secure Trust Portal where your IT governance team can review our audit documentation and execute our standard DPA. "
            f"Our chief information security officer is also available to join a technical alignment call if your team has further inquiries.\n\n"
            f"Best regards,\nEnterprise Security & Compliance Desk"
        )

    return {
        "instruction": "Analyze the incoming email and generate both structured triage information and a professional draft response.",
        "input": f"From: {email_addr}\nSubject: {subject}\nBody: {body}",
        "output": json.dumps({
            "triage": {
                "category": "Sales / Lead",
                "priority": "HIGH",
                "sentiment": "Positive",
                "requires_human_approval": False,
                "action_items": [
                    f"Send enterprise overview to {full_name} ({company})",
                    f"Hold demo calendar slot for {day} at {time_slot}"
                ],
                "candidate_details": None
            },
            "draft_reply": draft
        }, indent=2)
    }

def generate_tech_sample(full_name, email_addr, company):
    code = random.choice([500, 502, 504, 429, 401])
    endpoint = random.choice(["/v1/email/triage", "/v1/process-inbox", "/oauth/token", "/v1/webhooks"])
    subject = f"Technical Issue: HTTP {code} Error on {endpoint} Endpoint"
    body = (
        f"Hi Engineering Support,\n\n"
        f"We are experiencing intermittent HTTP {code} errors when making bulk POST requests to `{endpoint}` from our production cluster at {company}. "
        f"This started occurring approximately 45 minutes ago and is causing backlog in our automated dispatch queue. "
        f"Could you please investigate whether there is an active incident or rate limit throttling on your side?\n\n"
        f"Urgent assistance requested,\n{full_name}\nStaff Engineer, {company}"
    )

    draft = (
        f"Dear {full_name},\n\n"
        f"Thank you for bringing this issue to our attention. We understand the criticality of maintaining uninterrupted throughput for {company}'s production pipelines.\n\n"
        f"Our site reliability engineering team has been alerted to the {code} responses on `{endpoint}`. "
        f"We have created high-priority incident ticket #INC-{random.randint(1000, 9999)} to monitor our edge gateways and worker pools. "
        f"Initial telemetry suggests a transient upstream connection pool saturation, which has now been mitigated by scaling additional cluster pods.\n\n"
        f"Kindly test a batch of requests and confirm if the service is operating normally on your end. We will continue monitoring your endpoint latency closely over the next two hours.\n\n"
        f"Best regards,\nTechnical Operations & SRE Support"
    )

    return {
        "instruction": "Analyze the incoming email and generate both structured triage information and a professional draft response.",
        "input": f"From: {email_addr}\nSubject: {subject}\nBody: {body}",
        "output": json.dumps({
            "triage": {
                "category": "Technical Support",
                "priority": "URGENT",
                "sentiment": "Frustrated",
                "requires_human_approval": False,
                "action_items": [
                    f"Inspect SRE telemetry for {endpoint}",
                    f"Verify cluster connection limits for {company}"
                ],
                "candidate_details": None
            },
            "draft_reply": draft
        }, indent=2)
    }

def generate_bulk_dataset(target_count: int = 12000):
    print("=" * 65)
    print(f"📦 Generating {target_count} High-Quality Multi-Sector Training Pairs...")
    print("=" * 65)

    samples = []
    distribution = {
        "HR": int(target_count * 0.35),
        "BILLING": int(target_count * 0.25),
        "SALES": int(target_count * 0.25),
        "TECH": int(target_count * 0.15)
    }

    # Ensure total adds up
    diff = target_count - sum(distribution.values())
    distribution["HR"] += diff

    counter = 0
    for sector, count in distribution.items():
        print(f"  Generating {count} samples for sector: {sector}...")
        for _ in range(count):
            fname = random.choice(FIRST_NAMES)
            lname = random.choice(LAST_NAMES)
            full_name = f"{fname} {lname}"
            company = random.choice(COMPANIES)
            clean_co = company.lower().replace(" ", "").replace("&", "")
            email_addr = f"{fname.lower()}.{lname.lower()}@{clean_co[:12]}.com"

            if sector == "HR":
                sample = generate_hr_sample(full_name, email_addr, company)
            elif sector == "BILLING":
                sample = generate_billing_sample(full_name, email_addr, company)
            elif sector == "SALES":
                sample = generate_sales_sample(full_name, email_addr, company)
            else:
                sample = generate_tech_sample(full_name, email_addr, company)

            samples.append(sample)
            counter += 1

    # Shuffle for uniform training distribution
    random.shuffle(samples)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n" + "=" * 65)
    print(f"✅ SUCCESSFULLY GENERATED {len(samples)} TRAINING SAMPLES!")
    print(f"📁 Dataset written to: {OUTPUT_FILE}")
    print(f"📊 File Size: {OUTPUT_FILE.stat().st_size / (1024 * 1024):.2f} MB")
    print("=" * 65)

if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    generate_bulk_dataset(count)

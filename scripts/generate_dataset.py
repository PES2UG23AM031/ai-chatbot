import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"

CATEGORIES = {
    "admissions": {
        "intent": "admission_query",
        "answer": "Admissions are handled through the online admission portal. Applicants should submit the form, academic records, entrance score if applicable, ID proof, and pay the application fee before the published deadline.",
        "topics": ["eligibility", "application form", "documents", "deadline", "entrance test", "lateral entry", "management quota", "international admission"],
    },
    "courses": {
        "intent": "course_query",
        "answer": "The college offers undergraduate and postgraduate programs across engineering, computer applications, management, sciences, humanities, and research streams. Detailed syllabi and elective lists are available from the academic office.",
        "topics": ["BTech CSE", "AI ML", "ECE", "mechanical", "MBA", "MCA", "electives", "course duration"],
    },
    "fees": {
        "intent": "fees_query",
        "answer": "Fee details are published semester-wise on the student portal. Tuition, exam fee, hostel fee, transport fee, and refundable deposits must be paid through approved online payment channels.",
        "topics": ["tuition fee", "exam fee", "payment deadline", "late fee", "refund", "installments", "receipt", "fee structure"],
    },
    "scholarships": {
        "intent": "scholarship_query",
        "answer": "Scholarships are available for merit, sports, economically weaker sections, government categories, and special achievements. Students must upload proof documents and maintain the required academic standing.",
        "topics": ["merit scholarship", "government scholarship", "income certificate", "renewal", "sports scholarship", "minority scholarship", "application status"],
    },
    "hostel": {
        "intent": "hostel_query",
        "answer": "Hostel allotment is based on availability, distance, admission status, and fee payment. Rooms include Wi-Fi, study areas, dining access, security, and warden support.",
        "topics": ["room allotment", "hostel fee", "mess menu", "warden contact", "laundry", "Wi-Fi", "visiting hours", "vacating room"],
    },
    "transport": {
        "intent": "transport_query",
        "answer": "College buses operate on approved routes with fixed pickup points. Students can register for transport, renew passes, and check route changes through the transport office.",
        "topics": ["bus route", "pickup point", "bus pass", "transport fee", "route change", "driver contact", "lost pass"],
    },
    "placements": {
        "intent": "placement_query",
        "answer": "The placement cell coordinates training, company registrations, eligibility lists, interviews, offers, and joining formalities. Students should keep resumes and portal profiles updated.",
        "topics": ["placement eligibility", "average package", "company list", "resume review", "aptitude training", "offer letter", "placement policy"],
    },
    "internships": {
        "intent": "internship_query",
        "answer": "Internships may be arranged through the placement cell, faculty projects, industry partners, or self-sourced opportunities. Students must submit approval and completion certificates for academic credit.",
        "topics": ["internship approval", "NOC", "stipend", "credit", "certificate", "summer internship", "industry mentor"],
    },
    "attendance": {
        "intent": "attendance_query",
        "answer": "Students are expected to maintain the minimum attendance required by university rules, normally 75 percent unless a stricter department policy applies. Shortage cases require valid documentation.",
        "topics": ["minimum attendance", "medical leave", "attendance shortage", "condonation", "OD form", "attendance portal", "defaulter list"],
    },
    "exams": {
        "intent": "exam_query",
        "answer": "Exam schedules, hall tickets, seating plans, and result notices are published by the examination cell. Students must clear dues and attendance requirements before hall ticket generation.",
        "topics": ["exam timetable", "hall ticket", "revaluation", "supplementary exam", "internal marks", "exam fee", "result date", "seating plan"],
    },
    "library": {
        "intent": "library_query",
        "answer": "The library provides textbooks, journals, digital databases, previous question papers, reading rooms, and book renewal services. Students need a valid ID card for borrowing.",
        "topics": ["book issue", "book renewal", "fine", "digital library", "question papers", "library timing", "lost book"],
    },
    "faculty": {
        "intent": "faculty_query",
        "answer": "Faculty availability, mentoring hours, department contacts, and project guide allotment are coordinated by the department office and academic mentors.",
        "topics": ["faculty contact", "mentor meeting", "project guide", "office hours", "department HOD", "appointment", "recommendation letter"],
    },
    "events": {
        "intent": "event_query",
        "answer": "Events include technical fests, cultural programs, seminars, workshops, hackathons, sports meets, club activities, and alumni interactions. Registration links are shared through official channels.",
        "topics": ["technical fest", "cultural fest", "workshop", "hackathon", "sports day", "club registration", "event certificate"],
    },
    "certificates": {
        "intent": "certificate_query",
        "answer": "Certificates such as bonafide, conduct, migration, transcript, medium of instruction, and provisional certificates can be requested through the student services office with supporting details.",
        "topics": ["bonafide certificate", "transcript", "migration certificate", "conduct certificate", "provisional degree", "medium of instruction", "duplicate ID"],
    },
    "campus_rules": {
        "intent": "campus_rules_query",
        "answer": "Campus rules cover ID card usage, dress discipline, lab safety, anti-ragging compliance, library conduct, parking, device use, and respectful behavior in academic spaces.",
        "topics": ["ID card rule", "dress code", "parking", "anti ragging", "lab rules", "mobile phone policy", "discipline"],
    },
    "contacts": {
        "intent": "contact_query",
        "answer": "For verified assistance, contact the student helpdesk at helpdesk@university.edu, call +91-80-1234-5678, or visit the administrative block during working hours.",
        "topics": ["helpdesk", "admin office", "exam cell contact", "placement office", "accounts office", "hostel office", "emergency contact"],
    },
}

TEMPLATES = [
    "What is the process for {topic}?",
    "How do I get help with {topic}?",
    "Can you explain the college rule for {topic}?",
    "Where can I find details about {topic}?",
    "Who should I contact for {topic}?",
    "What documents are needed for {topic}?",
    "Is there an online option for {topic}?",
    "What is the deadline related to {topic}?",
    "Please give me information on {topic}.",
    "I need student support for {topic}.",
]


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for category, data in CATEGORIES.items():
        for topic in data["topics"]:
            for template in TEMPLATES:
                question = template.format(topic=topic)
                answer = f"{data['answer']} For {topic}, check the official portal notice first and then contact the relevant office if your case is specific."
                rows.append({"category": category, "intent": data["intent"], "question": question, "answer": answer})
    rows.extend(
        [
            {"category": "greeting", "intent": "greeting", "question": "Hello, can you help me?", "answer": "Hello. I can help with admissions, fees, courses, exams, hostels, transport, placements, certificates, and campus services."},
            {"category": "greeting", "intent": "greeting", "question": "Hi chatbot", "answer": "Hi. Ask me any college-related query and I will route it to the best answer."},
            {"category": "goodbye", "intent": "goodbye", "question": "Thank you, bye", "answer": "You are welcome. Contact the student helpdesk if you need a verified official update."},
            {"category": "goodbye", "intent": "goodbye", "question": "That solved my query", "answer": "Glad the query is resolved. Keep checking official notices for time-sensitive updates."},
        ]
    )
    return rows


def main() -> None:
    DATASETS.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    csv_path = DATASETS / "college_faq_dataset.csv"
    json_path = DATASETS / "college_faq_dataset.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "intent", "question", "answer"])
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()

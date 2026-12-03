# Demo app

Owner: Abdelrahman

Streamlit web app: the recruiter pastes a job description and uploads
resumes (PDF/DOCX); the app shows parsed fields, predicted category, fit
label, a ranked shortlist with matched/missing skills, and a CSV export.

It calls the single entry point `resumind.screen(job_description, resumes)`.

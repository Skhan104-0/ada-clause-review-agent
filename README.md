# NDA Clause Review Agent (CIS3730 final project)

Chat agent that reviews an NDA for the clauses a merger or entity conversion can trigger
(assignment, change of control, notice, termination), verifies every quote against the contract,
flags risks using a review playbook (RAG), and puts a human approval gate in front of its only action
(drafting a notice letter, which is never sent).

Run locally: `pip install -r requirements.txt`, `export GROQ_API_KEY=...`, `python app.py`.
Deployed on Render as a Python web service (start command `python app.py`, env var `GROQ_API_KEY`).
Demo uses synthetic NDAs only. Not legal advice.

"""Apply the user's approved PID disclosure without changing the original Word extraction."""

NOTICE_VERSION = "prolific-pid-24-hour-withdrawal-2026-12-16"
WITHDRAWAL_HOURS = 24
RESEARCH_EMAIL = "xiangqi.1.li@kcl.ac.uk"
WITHDRAWAL_CUTOFF = (
    f"You can request withdrawal of your questionnaire response within {WITHDRAWAL_HOURS} hours of final submission. "
    f"After {WITHDRAWAL_HOURS} hours, you cannot withdraw your response from the study."
)
WITHDRAWAL_CONTACT = (
    f"To request withdrawal, message the research team through Prolific or email {RESEARCH_EMAIL}. "
    "Include your Prolific ID so we can find your response."
)
CONSENT_WITHDRAWAL = (
    f"I understand that I can request withdrawal of my questionnaire response within {WITHDRAWAL_HOURS} hours of final submission. "
    f"To request withdrawal, I can message the research team through Prolific or email {RESEARCH_EMAIL}. "
    "I will include my Prolific ID so the team can find my response. "
    f"After {WITHDRAWAL_HOURS} hours, I cannot withdraw my response from the study."
)
DATA_RIGHTS_NOTICE = "This study withdrawal deadline does not limit any data-protection rights that apply to you."

REPLACEMENTS = {
    "how people expect a robot to move and act around others in shared indoor spaces":
    "how people expect a robot to move and act around others in shared spaces",
    "After reading this sheet and choosing whether to take part, you may watch a short introductory video.":
    "The start page includes a short introductory video, this information sheet, and a consent question.",
    "The response record contains your answers, the image or scenario you reviewed, a submission time, and a randomly generated response ID. The questionnaire does not ask you to enter your name, email address, signature, or Prolific ID, and the response record does not save a Prolific ID. Prolific handles study access and payment separately. A free-text answer could still identify someone if you include personal details, so please do not enter them.":
    "Your saved record contains your answers, the image or scenario you reviewed, timestamps, a random response ID, and your Prolific ID if supplied in the study link. We use the Prolific ID only to match and manage study submissions in the restricted research database. We do not record the Prolific study ID or session ID. We do not collect your name, personal contact details, or other information that directly identifies you. Your Prolific ID is a code assigned by Prolific, not your name. Please do not enter identifying details in free-text answers.",
    "The completed response contains answers, the image or scenario reviewed, a submission time, and a random response ID. It does not save a Prolific ID, name, email address, or signature. Please avoid entering identifying details in free text.":
    "The saved record contains answers, the image or scenario reviewed, timestamps, a random response ID, and your Prolific ID if supplied in the study link. We use this ID only to match and manage your study submission. We do not ask for your name, email address, or signature. Please avoid entering identifying details in free text.",
    "After you submit, we may not be able to find and remove your individual response. The response record does not contain your name or Prolific ID, and responses may be de-identified or combined with others for analysis. Please decide whether to submit before you finish the questionnaire.":
    WITHDRAWAL_CUTOFF + " " + WITHDRAWAL_CONTACT + " " + DATA_RIGHTS_NOTICE,
    "You can stop before you submit the questionnaire without giving a reason. Closing the page before final submission does not add a completed response to the research response database.":
    "You can stop taking part before final submission by closing the page, without giving a reason. Submitted page answers are saved, even before final submission. Closing the page does not submit a completed questionnaire.",
    "This is a minimum-risk online study. Some generated hospital or campus scenes may show people needing assistance or sharing limited space, but no graphic content is intended. You can stop before submitting if you do not wish to continue. Please do not type your name, contact details, or other identifying information in a free-text answer.":
    "This study involves viewing AI-generated scenes and answering questions online. It does not involve physical interaction with a robot. You can stop before final submission. Please do not enter your name, contact details, or other identifying information in free-text answers.",
    "I understand that the saved research response is anonymous. It contains my answers, the image ID, a submission time, and a random response ID. It does not contain my name, contact details, or Prolific ID.":
    "I understand that my Prolific ID, if supplied in the study link, is saved with my answers, the image ID, timestamps, and a random response ID. It is used only to match and manage my study submission. The research team does not ask for my name or contact details.",
    "I understand that the random response ID is not linked to my Prolific ID or my identity in the saved research response.":
    "I understand that the research team can use my Prolific ID to link my saved answers to my study submission. My Prolific ID will not be published.",
    "I understand that the research team may not be able to find or remove my answer after submission, especially after it is combined with other answers.":
    CONSENT_WITHDRAWAL,
    "anonymous study records": "confidential study records",
    "anonymous or combined findings": "de-identified or combined findings",
    "my anonymous questionnaire answers": "my questionnaire answers",
}


def participant_text(text: str) -> str:
    for original, replacement in REPLACEMENTS.items():
        text = text.replace(original, replacement)
    return text

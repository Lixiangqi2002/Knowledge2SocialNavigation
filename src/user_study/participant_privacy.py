"""Apply the user's approved PID disclosure without changing the original Word extraction."""

NOTICE_VERSION = "prolific-pid-2026-12-15"

REPLACEMENTS = {
    "The response record contains your answers, the image or scenario you reviewed, a submission time, and a randomly generated response ID. The questionnaire does not ask you to enter your name, email address, signature, or Prolific ID, and the response record does not save a Prolific ID. Prolific handles study access and payment separately. A free-text answer could still identify someone if you include personal details, so please do not enter them.":
    "Your saved record contains your answers, the image or scenario you reviewed, timestamps, a random response ID, and your Prolific ID if supplied in the study link. We use the Prolific ID only to match and manage study submissions in the restricted research database. We do not record the Prolific study ID or session ID. We do not ask for your name, email address, or signature. Please do not enter identifying details in free-text answers. Your Prolific ID labels your record without using your name. This means the research record is pseudonymous, not fully anonymous.",
    "The completed response contains answers, the image or scenario reviewed, a submission time, and a random response ID. It does not save a Prolific ID, name, email address, or signature. Please avoid entering identifying details in free text.":
    "The saved record contains answers, the image or scenario reviewed, timestamps, a random response ID, and your Prolific ID if supplied in the study link. We use this ID only to match and manage your study submission. We do not ask for your name, email address, or signature. Please avoid entering identifying details in free text.",
    "After you submit, we may not be able to find and remove your individual response. The response record does not contain your name or Prolific ID, and responses may be de-identified or combined with others for analysis. Please decide whether to submit before you finish the questionnaire.":
    "If you wish to request removal of your saved answers, contact the research team and provide your Prolific ID if you have one. The team can use the ID while it remains linked to your record. We may be unable to remove answers after that link is removed or results are combined for analysis.",
    "I understand that the saved research response is anonymous. It contains my answers, the image ID, a submission time, and a random response ID. It does not contain my name, contact details, or Prolific ID.":
    "I understand that my Prolific ID, if supplied in the study link, is saved with my answers, the image ID, timestamps, and a random response ID. It is used only to match and manage my study submission. The research team does not ask for my name or contact details.",
    "I understand that the random response ID is not linked to my Prolific ID or my identity in the saved research response.":
    "I understand that the research team can use my Prolific ID to link my saved answers to my study submission. My Prolific ID will not be published.",
    "anonymous study records": "confidential study records",
    "anonymous or combined findings": "de-identified or combined findings",
    "my anonymous questionnaire answers": "my questionnaire answers",
}


def participant_text(text: str) -> str:
    for original, replacement in REPLACEMENTS.items():
        text = text.replace(original, replacement)
    return text

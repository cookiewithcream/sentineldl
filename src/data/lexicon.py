"""Word lists and sentence templates for the synthetic corpus.

Everything here is invented or generic on purpose: no real personal data is
used, so the corpus can be regenerated and shared freely.

Two pools exist for the *test* split on purpose:

  * ``HELDOUT_FIRST_NAMES`` / ``HELDOUT_LAST_NAMES`` - names that never appear
    in training, so the PERSON score measures generalisation to unseen names
    instead of memorisation;
  * ``HELDOUT_TEMPLATES`` - phrasings the model never sees while training.

That is what keeps the reported test numbers honest: the validation split
(same distribution as training) is used for model selection, and the test
split answers the harder question "does it work on wording it has not seen?".
"""

FIRST_NAMES = [
    "Ahmed", "Mohamed", "Mahmoud", "Omar", "Youssef", "Karim", "Tarek", "Hassan",
    "Amr", "Sherif", "Hany", "Khaled", "Mostafa", "Ali", "Ibrahim", "Nour",
    "Mona", "Sara", "Salma", "Layla", "Dina", "Heba", "Yasmin", "Aya", "Nadia",
    "Rania", "Mariam", "Hala", "Farida", "Ghada", "John", "Sarah", "Michael",
    "Emma", "Daniel", "Laura", "Peter", "Anna", "David", "Julia", "Robert",
    "Clara", "Thomas", "Nina", "Oscar", "Elena", "Marc", "Sofia", "Adam", "Rana",
]

LAST_NAMES = [
    "Hassan", "Ibrahim", "El-Sayed", "Abdel-Rahman", "Mostafa", "Fahmy",
    "Shawky", "Nabil", "Kamal", "Zaki", "Rashad", "Farouk", "Sami", "Adel",
    "Fouad", "Mansour", "Sultan", "Hegazy", "El-Masry", "Abdel-Aziz", "Nassar",
    "Smith", "Johnson", "Brown", "Miller", "Davis", "Wilson", "Clark", "Lewis",
    "Walker", "Young", "Baker", "Rossi", "Muller", "Schmidt", "Novak", "Costa",
]

# never used for training - test split only
HELDOUT_FIRST_NAMES = [
    "Bilal", "Ziad", "Hussein", "Amira", "Nesma", "Tamer", "Ramy", "Injy",
    "Sherouk", "Fady", "Maged", "Abeer", "Rasha", "Kareem", "Noha", "Sophie",
    "Lucas", "Hannah", "Victor", "Irene", "Ola", "Mina", "Yara", "Ashraf",
]

HELDOUT_LAST_NAMES = [
    "Qenawy", "El-Banna", "Abdel-Ghany", "Sobhy", "Zayed", "Barakat", "Shaheen",
    "El-Din", "Gaber", "Hamdy", "Riad", "Selim", "Tawfik", "Wahba", "Fletcher",
    "Harrison", "Barnes", "Moreau", "Weber", "Larsen", "Farag", "Shehata",
]

CITIES = ["Cairo", "Giza", "Alexandria", "Nasr City", "Maadi", "Heliopolis",
          "Zamalek", "Dokki", "6th of October City", "Port Said", "Mansoura"]

DISTRICTS = ["Downtown", "Garden City", "Mohandessin", "Smouha", "Roushdy",
             "El Rehab", "Sheikh Zayed", "Agouza"]

STREETS = ["El Nasr", "Tahrir", "Pyramids", "Abbas El Akkad", "Gameat El Dowal",
           "Makram Ebeid", "Corniche El Nil", "Salah Salem", "El Hegaz",
           "Mostafa El Nahas", "Ahmed Orabi", "Ramses"]

EMAIL_DOMAINS = ["example.com", "mail.example.net", "corp-mail.com",
                 "company.co", "outlook.com", "gmail.com", "acme-eg.com",
                 "niletech.io", "support-desk.org"]

# --------------------------------------------------------------------------
# Plain sentences with no sensitive data
# --------------------------------------------------------------------------
BENIGN_SENTENCES = [
    "Thanks for the quick reply.",
    "The meeting moved to Monday at 10:00 in room 4B.",
    "Please review the attached report before Thursday.",
    "Order 48213 was shipped this morning.",
    "Our office is closed on public holidays.",
    "Let me know if you need anything else from my side.",
    "The invoice total is 1,240 EGP for this quarter.",
    "Version 3.2.1 fixed the login bug on the dashboard.",
    "Ticket 99123 has been assigned to the support team.",
    "We should finalise the budget by next week.",
    "The training session covers the new onboarding flow.",
    "Kindly find the summary below.",
    "I will follow up after the weekend.",
    "The dashboard shows a small drop in traffic.",
    "Acme Corp and Nile Tech signed the agreement yesterday.",
    "Reference 2024-5591 covers the March shipment.",
    "Please keep this message confidential.",
    "The client asked for a demo next Tuesday.",
    "He said the report looks fine.",
    "Our team in Giza handles the logistics.",
    "The shipment left the warehouse yesterday.",
    "Her office is on the third floor.",
    "They moved the standup to 9:30.",
    "The printer on the second floor is broken.",
    "Two more approvals are needed before the deadline.",
    "The traffic on the ring road was heavy again.",
    "We closed the quarter with 148 new accounts.",
    "The workshop runs from 9 am to 4 pm.",
    "Please archive the old tickets before the migration.",
    "The design review is booked for room 2A.",
    "Our supplier confirmed the delivery window.",
    "The report is due on the 12th.",
    "We are hiring two analysts this quarter.",
    "The mobile app crashes on the login screen.",
    "Their team uses a different ticketing system.",
    "The budget sheet is on the shared drive.",
]

# Sentences built to look *almost* sensitive: numbers, capitals, cue words.
# These are the hard negatives that keep the model from tagging every digit run.
DISTRACTOR_SENTENCES = [
    "The password policy was updated last week.",
    "Please reset your password from the settings page.",
    "Our card payments are handled by the bank.",
    "The email server was restarted this morning.",
    "Use the address printed on our website for courier pickup.",
    "Call the reception desk if nobody answers.",
    "Invoice 2024-5591 was paid on 12/05/2024.",
    "The release is scheduled for 2024-06-01 at 14:30.",
    "Product PRD-4821-XY is out of stock.",
    "The brand colour is #1f4e79 in the new theme.",
    "Version 3.2.1 of the client ships on Monday.",
    "Employee 88214 moved to the Cairo office.",
    "The Cairo branch handles corporate accounts.",
    "The Finance Team approved the new vendor.",
    "Our Giza office opens at 8 am.",
    "The Nile Tech contract renews in March.",
    "Ticket 99123 mentions a login failure, nothing else.",
    "Order 4821390 arrived with two missing items.",
    "The refund reference is REF-77120-EG.",
    "Their key account manager will visit on Sunday.",
    "We rotated the password policy but no values changed.",
    "The address label was printed twice by mistake.",
    "The phone lines were down for twenty minutes.",
    "Support closed 41 tickets before noon.",
    "The API documentation moved to a new portal.",
    "The token budget for the quarter is nearly spent.",
    "Server maintenance is planned for Friday night.",
    "The contract mentions a 30 day notice period.",
    "Please confirm the meeting notes by tomorrow.",
    "Our courier delivers between 10 am and 2 pm.",
    "The invoice numbering restarted at 1001 this year.",
    "Our contract with Acme Corp expires in June.",
    "The support line is open from 9 to 5.",
    "The badge reader rejected my card twice.",
    "The server room is on the fourth floor.",
    "Their branch in Alexandria handles the paperwork.",
    "The new key account manager starts on Sunday.",
    "Please use the contact form instead of replying.",
    "The refund policy changed in March.",
    "We archived 1,204 tickets last quarter.",
    "The password reset link expires in one hour.",
    "Their billing address differs from the delivery address.",
]

# --------------------------------------------------------------------------
# Templates used for training and validation
# --------------------------------------------------------------------------
TEMPLATES = [
    "Please contact {PERSON} at {EMAIL} regarding the invoice.",
    "Send the signed copy to {EMAIL} before Thursday.",
    "You can reach {PERSON} on {PHONE} after 5 pm.",
    "Payment should be transferred to IBAN {IBAN}.",
    "Use card {CC} for the deposit and keep the receipt.",
    "The gateway at {IP} keeps rejecting requests.",
    "Login with the shared account and password: {PASSWORD}",
    "Rotate the API key {APIKEY} before the next release.",
    "The customer national ID is {NID}.",
    "Deliver the package to {ADDRESS}.",
    "Signed by {PERSON} on behalf of the finance team.",
    "Customer record: {PERSON}, {NID}, {PHONE}.",
    "Forward the statement to {EMAIL} and cc {EMAIL2}.",
    "The server {IP} returned 502 again this morning.",
    "Password for the shared mailbox is {PASSWORD}.",
    "Contact {PERSON} ({PHONE}) about the building access.",
    "Bank details: {IBAN}, account holder {PERSON}.",
    "Address on file: {ADDRESS}.",
    "Her email is {EMAIL}; the backup contact is {PERSON}.",
    "New API token: {APIKEY} - store it in the vault.",
    "Card on file {CC} expires next year.",
    "Applicant {PERSON}, ID {NID}, phone {PHONE}, email {EMAIL}.",
    "Please courier the documents to {ADDRESS} by Sunday.",
    "Set the router {IP} to use the new key {APIKEY}.",
    "The account password {PASSWORD} was shared in the chat.",
    "Reach the site manager {PERSON} at {EMAIL} or {PHONE}.",
    "Kindly confirm the delivery address {ADDRESS} today.",
    "The new hire {PERSON} starts on Sunday; ID {NID} is pending.",
    "Pay the vendor with card {CC} and email the receipt to {EMAIL}.",
    "Our monitoring shows {IP} is unreachable since 3 am.",
    "Use {APIKEY} when calling the billing service.",
    "Her mobile {PHONE} is the fastest way to reach her.",
    "Transfer the deposit to {IBAN} and notify {PERSON}.",
    "The parcel for {PERSON} goes to {ADDRESS}.",
    "Reset the password {PASSWORD} on the admin panel tonight.",
    "Please send {EMAIL} the signed form before Friday.",
    "Contact {PERSON} at {PHONE} if the card {CC} is declined.",
    "The customer emailed {EMAIL} asking for a refund.",
    "Update the record for {PERSON} with phone {PHONE}.",
    "Our bank confirmed the IBAN {IBAN} on Monday.",
    "Keep the key {APIKEY} out of the repository.",
    "The applicant wrote {EMAIL} on the form.",
    "Dial {PHONE} and ask for {PERSON}.",
    "We shipped the replacement to {ADDRESS} yesterday.",
    "Kindly send the invoice to {EMAIL} and keep the copy.",
    "Our finance lead {PERSON} approves anything above 10,000 EGP.",
    "The driver will call {PHONE} when he arrives.",
    "Update the beneficiary IBAN to {IBAN} before the next transfer.",
    "The terminal at {IP} lost its connection at noon.",
    "Use the service key {APIKEY} for the sandbox only.",
    "Her laptop password {PASSWORD} was written on a sticky note.",
    "The tenant {PERSON} signed for apartment 12.",
    "Deliver the spare parts to {ADDRESS} before noon.",
    "We verified the national ID {NID} at the counter.",
    "The refund goes back to card {CC} within five days.",
    "Please forward this to {EMAIL} and delete the original.",
    "Ask {PERSON} for the invoice number.",
    "The client mobile is {PHONE}.",
    "Our office address is {ADDRESS}.",
    "The vendor portal is hosted at {IP}.",
    "The new admin password is {PASSWORD}, change it after login.",
    "The applicant ID {NID} does not match the certificate.",
    "Send the welcome pack to {ADDRESS}.",
    "The integration uses key {APIKEY} and rotates monthly.",
    "Please cc {EMAIL} on all correspondence.",
    "The technician {PERSON} will visit between 2 and 4 pm.",
    "Settle the balance by card {CC} at reception.",
    "Transfer the amount to {IBAN} today.",
    "Reach the account manager on {PHONE}.",
    "Our records show {PERSON} as the account holder.",
    "The backup server {IP} is in the Giza rack.",
    "The courier needs the address {ADDRESS} printed clearly.",
    "Her work email {EMAIL} bounces.",
    "The temporary passcode {PASSWORD} expires tonight.",
    "We store the key {APIKEY} in the secrets manager.",
    "The visitor {PERSON} left an ID card at reception.",
    "Send the signed NDA to {ADDRESS}.",
    "The customer card {CC} was declined twice.",
    "Their office line {PHONE} is busy.",
    "Please confirm the IBAN {IBAN} with the bank.",
    "The dataset contains the national ID {NID} of every applicant.",
    "Our monitoring tool pings {IP} every minute.",
    "Ask {PERSON} to reset the password {PASSWORD}.",
    "The shipment address {ADDRESS} was entered by hand.",
    "Use {EMAIL} for invoices and {EMAIL2} for support.",
    "The key {APIKEY} belongs to the staging environment.",
    "Their new hire {PERSON} starts next month.",
    "We emailed the statement to {EMAIL} yesterday.",
    "The phone {PHONE} is the office line, not a mobile.",
]

# --------------------------------------------------------------------------
# Templates the test split uses and training never sees
# --------------------------------------------------------------------------
HELDOUT_TEMPLATES = [
    "For anything urgent, dial {PHONE} and ask for the duty engineer.",
    "Statements go out from {EMAIL} on the first of each month.",
    "The landlord {PERSON} collects the rent at {ADDRESS}.",
    "Their gateway {IP} drops packets after 10 pm.",
    "Store the secret {PASSWORD} in the vault, not in a note.",
    "The new integration key is {APIKEY} and it expires in June.",
    "Wire it to {IBAN} with the reference shown below.",
    "Charge {CC} for the annual plan starting today.",
    "Confirm the ID {NID} against the passport before onboarding.",
    "The applicant {PERSON} can be reached at {PHONE}.",
    "Mail the signed contract to {ADDRESS}.",
    "Copy {PERSON} on the reply; the address is {EMAIL}.",
    "Whoever holds {APIKEY} can read the whole bucket.",
    "Their old passphrase {PASSWORD} still works, which is the problem.",
    "A courier will collect the samples from {ADDRESS}.",
    "The reviewer {PERSON} left comments about the {IP} migration.",
    "Pay the balance into {IBAN} and send the proof to {EMAIL}.",
    "We charged {CC} twice by mistake and refunded one.",
    "The badge for {PERSON} lists ID {NID}.",
    "Anything from {IP} after midnight should be blocked.",
]

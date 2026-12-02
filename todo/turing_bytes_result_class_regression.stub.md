# Correct the forged bytes result class regression

SpeakToMe ticket `56e3c3acdfa54e8a8152c7008bc133fe` is investigating. The forged `SOURCE_CALL_RESULT_IDENTITY` revision now has a fresh source cell on Turing review `cd66233458f74150b124b2bb6789571a` (head `879b64578c2e5811da483ce10f367a4dac3a0c34`); the exact two-test file passed with the native Nodus tensor core connected. Await independent review and landing, then verify the broader native bytes output requirement before closing the ticket.

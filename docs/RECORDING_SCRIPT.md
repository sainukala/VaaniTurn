# Recording script: be the VaaniTurn caller

Read each line the way you would on a real phone call. Record each line as its own file and name it
exactly as shown (any phone voice-memo format is fine: .m4a, .wav, .mp3).

**How to record:** a quiet room, phone about 15 cm from your mouth, normal speaking volume.
Start the recording, wait one second, say the line, wait one second, stop.

**Numbers:** say the digits one by one, in Hindi or English, however you naturally would ("nine eight four five" or
"नौ आठ चार पाँच"). Where it says *(pause)*, actually pause: that hesitation is what we are testing.

**Backchannels and interruptions** are short: say them as if you are reacting while the agent is still talking.

Put all the files in one folder (for example `recordings/sai/`) and tell Claude where it is.

## Loan EMI reminder, caller pays by Monday

*Who you are:* Sushma Patil, Pune, calm. *What you want:* Confirm the EMI amount, promise to pay next Monday, and ask for the payment link on a given number.

| # | File name | Say this | When |
| :-- | :-- | :-- | :-- |
| 1 | `emi_reminder__greet.m4a` | हाँ जी, बोलिए। | your turn |
| 2 | `emi_reminder__confirm_identity.m4a` | हाँ हाँ, मैं सुषमा बोल रही हूँ। बोलिए क्या बात है? | your turn |
| 3 | `emi_reminder__backchannel_while_bot_explains.m4a` | हाँजी। | while the agent is talking |
| 4 | `emi_reminder__loan_last4.m4a` | अकाउंट के last four digits 4 8 2 1 हैं। | your turn |
| 5 | `emi_reminder__confirm_amount.m4a` | हाँ, EMI 15,300 रुपये की है ना? ठीक है। | your turn |
| 6 | `emi_reminder__promise_date.m4a` | मैं next Monday तक pay कर दूँगी। | your turn |
| 7 | `emi_reminder__give_phone.m4a` | payment link इस नंबर पर भेज दीजिए, … (pause about 1 s) … एक second, 9 8 4 5 … (pause) … 6 2 1 0 … (pause) … 7 3। | your turn |
| 8 | `emi_reminder__stop_wrong_number.m4a` | रुको रुको, number गलत सुन लिया, फिर से बोलिए। | interrupt the agent |
| 9 | `emi_reminder__close.m4a` | हाँ ठीक है, धन्यवाद। | your turn |

## KYC address update with pincode

*Who you are:* Meena Iyer, Bengaluru, hesitant. *What you want:* Change registered address to a new flat in Bangalore and confirm the pincode.

| # | File name | Say this | When |
| :-- | :-- | :-- | :-- |
| 1 | `kyc_address__opening.m4a` | हेलो, मुझे अपना address update करना है, KYC के लिए। | your turn |
| 2 | `kyc_address__verify_phone.m4a` | मेरा registered number 9 7 4 1 0 … (pause) … 0 2 2 6 6 है। | your turn |
| 3 | `kyc_address__new_address.m4a` | नया address है flat number बारह, Koramangala, Bangalore। | your turn |
| 4 | `kyc_address__pincode_with_hesitation.m4a` | हाँ, पिनकोड है... … (pause about 2 s) … एक second, … (pause about 1 s) … 5 6 0 0 3 4। | your turn |
| 5 | `kyc_address__backchannel_during_readback.m4a` | हाँ। | while the agent is talking |
| 6 | `kyc_address__confirm.m4a` | हाँ हाँ, सही है। | your turn |
| 7 | `kyc_address__thanks.m4a` | ठीक है, thank you। | your turn |

## Read an OTP aloud with a pause in the middle

*Who you are:* Rohini Verma, Delhi, calm. *What you want:* Read out the OTP received by SMS, pausing between the two halves.

| # | File name | Say this | When |
| :-- | :-- | :-- | :-- |
| 1 | `otp_verification__hello.m4a` | हेलो, हाँ बोलिए। | your turn |
| 2 | `otp_verification__reading_otp.m4a` | हाँ OTP आया है, 4 8 2 … (pause) … 9 1 5। | your turn |
| 3 | `otp_verification__wrong_readback.m4a` | नहीं नहीं, आख़िरी तीन digits गलत हैं। | interrupt the agent |
| 4 | `otp_verification__repeat_otp.m4a` | फिर से बोलती हूँ, 4 8 2 … (pause) … 9 1 5। | your turn |
| 5 | `otp_verification__end.m4a` | ठीक है, thank you। | your turn |

Lines use a woman's verb forms (बोल रही हूँ, कर दूँगी). If a man records, just say them naturally
(बोल रहा हूँ, कर दूँगा); the scoring does not depend on it.

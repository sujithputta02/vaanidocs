# 2-minute demo script (screen-record with your voice)

0:00  "I'm Sujith, final-year DSU Bengaluru. This is VaaniDocs — ask college
       documents by voice in Kannada, Telugu, Hindi, English, or mixed."
0:10  Ask in Kanglish: "Exam fees katbeku last date yavaga, fine illa de?"
      → show Saaras v3 codemix transcript (kn-IN), spoken Kanglish answer,
        citation, first-audio latency (~1s), and per-stage latency bars.
0:40  Ask in Tenglish: "Revaluation fee entha and photocopy cost entha?"
      → show te-IN detection, streaming playback, citation, est. ₹/query.
1:05  Ask something NOT in docs: "Canteen lo biryani price entha?"
      → system refuses cleanly in the same language mix. "Grounded — no hallucination."
1:25  Show eval + latency tables: 40 questions (EN/Hinglish/Tenglish/Kanglish),
      retrieval hit-rate, grounded rate, refusal accuracy, and <1s p50 first-audio.
1:45  "Built on Saaras v3, Sarvam-105B-conversations, and Bulbul v3. Code and
       evals are on GitHub. Looking for an intern role on API/agents/document-AI
       in Bengaluru, Jan–Jun 2027." End card: name, GitHub, email.

// Model metrics shown in the "Metrics" tab. Static numbers, not live.
//
// NEW: Auto-AVSR (LRS3_V_WER19.1) through the real backend (POST /transcribe, history "[]"),
//      measured 2026-12-09 on data/clips/rhea (30 clips, 133 words, eval/sentences.txt).
//      WER/CER: jiwer, same normalisation as eval/wer.py. CIs: Wilson 95%.
// OLD: v1 prototype (tag v1-prototype), ResNet-18 + BiLSTM phrase classifier on MIRACL-VC1,
//      numbers from legacy/ANALYSIS.md section 3.1 (3 unseen speakers).

export const NEW_MODEL = {
  name: "Auto-AVSR (current app)",
  measuredOn: "2026-12-09",
  speakers: 1,
  clips: 30,
  words: 133,
  werRaw: 0.4511,
  werCorrected: 0.391,
  cerRaw: 0.3445,
  cerCorrected: 0.3027,
  exactRaw: { k: 12, n: 30, ci: [0.246, 0.577] },
  exactCorrected: { k: 15, n: 30, ci: [0.332, 0.668] },
  inTop5: { k: 16, n: 30, ci: [0.361, 0.698] },
  medianModelSeconds: 4.78,
  medianTotalSeconds: 6.83,
};

// Phrase-classification accuracy on unseen speakers (legacy/ANALYSIS.md, table 3.1).
export const OLD_MODEL = [
  { model: "demo_miracl.pt (shipped default)", classes: 2, acc: 0.55, n: 60, ci: [0.43, 0.67], chance: 0.5, seen: null },
  { model: "demo_miracl_3c_centered.pt (best)", classes: 3, acc: 0.667, n: 90, ci: [0.57, 0.76], chance: 0.333, seen: 0.983 },
  { model: "demo_miracl_4phrases.pt", classes: 4, acc: 0.458, n: 120, ci: [0.37, 0.55], chance: 0.25, seen: 0.887 },
  { model: "demo_miracl_all10.pt", classes: 10, acc: 0.32, n: 300, ci: [0.27, 0.38], chance: 0.1, seen: null },
];

// Per-clip results for the new model (normalised: lowercase, no punctuation).
// Manual review rubric: intentPreserved is for a non-exact output that keeps the central
// request or statement. It is a human judgment over these saved outputs, not a model score.
export const CLIPS = [
  {
    "ref": "how are you doing today",
    "raw": "hello my name is",
    "corrected": "hello my name is",
    "inTop5": false
  },
  {
    "ref": "can i have some water",
    "raw": "can i have some water",
    "corrected": "can i have some water",
    "inTop5": true
  },
  {
    "ref": "i am feeling very tired",
    "raw": "i am feeling very tired",
    "corrected": "i am feeling very tired",
    "inTop5": true
  },
  {
    "ref": "what time is it now",
    "raw": "water came into the house",
    "corrected": "water came into the house",
    "inTop5": false
  },
  {
    "ref": "please call my mother",
    "raw": "please call my mother",
    "corrected": "please call my mother",
    "inTop5": true
  },
  {
    "ref": "thank you so much",
    "raw": "thank you so much for your help",
    "corrected": "thank you so much for your help",
    "inTop5": true,
    "intentPreserved": true,
    "intentReason": "Same gratitude; adds a reason for the thanks."
  },
  {
    "ref": "i need to see a doctor",
    "raw": "i need to see a doctor right now",
    "corrected": "i need to see a doctor right now",
    "inTop5": false,
    "intentPreserved": true,
    "intentReason": "Same doctor request; adds urgency."
  },
  {
    "ref": "where is the bathroom",
    "raw": "where is the bathroom",
    "corrected": "where is the bathroom",
    "inTop5": true
  },
  {
    "ref": "i would like some tea",
    "raw": "i would like something",
    "corrected": "i would like something",
    "inTop5": true
  },
  {
    "ref": "can you help me please",
    "raw": "can you please help me now",
    "corrected": "can you please help me now",
    "inTop5": false,
    "intentPreserved": true,
    "intentReason": "Same request for help; adds urgency."
  },
  {
    "ref": "see you tomorrow morning",
    "raw": "see you tomorrow morning",
    "corrected": "see you tomorrow morning",
    "inTop5": true
  },
  {
    "ref": "the weather is nice today",
    "raw": "the weather is like short hair",
    "corrected": "the weather is nice today",
    "inTop5": false
  },
  {
    "ref": "i am hungry",
    "raw": "i am ugly",
    "corrected": "i am hungry",
    "inTop5": true
  },
  {
    "ref": "turn off the lights please",
    "raw": "the third line of peace",
    "corrected": "this is the land of peace",
    "inTop5": false
  },
  {
    "ref": "let us go for a walk",
    "raw": "let us go for a walk",
    "corrected": "let us go for a walk",
    "inTop5": true
  },
  {
    "ref": "what is your name",
    "raw": "what is your name",
    "corrected": "what is your name",
    "inTop5": true
  },
  {
    "ref": "i do not understand",
    "raw": "i do not understand",
    "corrected": "i do not understand",
    "inTop5": true
  },
  {
    "ref": "please speak more slowly",
    "raw": "please speak more slowly",
    "corrected": "please speak more slowly",
    "inTop5": true
  },
  {
    "ref": "i will be back soon",
    "raw": "i will be back soon",
    "corrected": "i will be back soon",
    "inTop5": true
  },
  {
    "ref": "open the window please",
    "raw": "can you open the window for me",
    "corrected": "can you open the window for me",
    "inTop5": false,
    "intentPreserved": true,
    "intentReason": "Same request to open the window, rephrased politely."
  },
  {
    "ref": "good morning everyone",
    "raw": "i need to get there",
    "corrected": "i need to get there",
    "inTop5": false
  },
  {
    "ref": "how was your day",
    "raw": "i want your name",
    "corrected": "i want your name",
    "inTop5": false
  },
  {
    "ref": "i love this song",
    "raw": "i love this movie",
    "corrected": "i love this movie",
    "inTop5": false
  },
  {
    "ref": "can we talk later",
    "raw": "can we talk later",
    "corrected": "can we talk later",
    "inTop5": true
  },
  {
    "ref": "my head hurts",
    "raw": "my god",
    "corrected": "my head hurts",
    "inTop5": true
  },
  {
    "ref": "where are my keys",
    "raw": "when i might eat",
    "corrected": "when i might eat",
    "inTop5": false
  },
  {
    "ref": "it is too cold in here",
    "raw": "it's a new war in india",
    "corrected": "it's a new war in india",
    "inTop5": false
  },
  {
    "ref": "have a good night",
    "raw": "have a good night",
    "corrected": "have a good night",
    "inTop5": true
  },
  {
    "ref": "i am very happy today",
    "raw": "i need to take my money",
    "corrected": "i need to take my medicine",
    "inTop5": false
  },
  {
    "ref": "please close the door",
    "raw": "please go to the court",
    "corrected": "please hold the door",
    "inTop5": false
  }
];

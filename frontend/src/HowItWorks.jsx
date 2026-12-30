import { useState } from "react";

const ANN_STEPS = [
  {
    title: "Camera frames",
    short: "640 × 480 webcam",
    tag: "BROWSER · WEBSOCKET",
    detail: "The browser captures silent 640 × 480 webcam video at about 15 frames per second. It draws each frame to a canvas, JPEG-encodes it, and streams it to the backend over a WebSocket. It waits for the backend’s reply before sending the next frame.",
    facts: ["Video only; camera audio is off", "About 15 JPEG frames per second", "Push-to-talk or sliding window"],
  },
  {
    title: "Find the lips",
    short: "MediaPipe landmarks",
    tag: "FACE MESH",
    detail: "The backend decodes each JPEG and runs MediaPipe Face Mesh. It takes the lip-contour landmarks, converts their positions to pixels, and finds a square region centered on the mouth. If face tracking misses some frames, the pipeline can reuse the last good crop; too many misses stop the prediction.",
    facts: ["Uses lip landmarks, not the whole face as model input", "Square crop follows the lip position", "Returns a face-not-found error when needed"],
  },
  {
    title: "Convert to grayscale",
    short: "Mouth → gray crop",
    tag: "OPENCV PREPROCESSING",
    detail: "Yes: this ANN prototype converts each BGR camera frame to grayscale. It crops a square around the lips with padding, then resizes that mouth patch to 88 × 88 pixels. The CNN receives this one-channel mouth image, not the original color frame.",
    facts: ["Grayscale conversion is explicit in preprocess.py", "Crop size: 88 × 88 pixels", "One grayscale channel into the CNN"],
  },
  {
    title: "Build a 24-frame clip",
    short: "Trim · fill · resample",
    tag: "TEMPORAL PREPROCESSING",
    detail: "For push-to-talk, missing crops are filled from the last usable frame and still frames before or after the phrase can be trimmed with a motion heuristic. The remaining clip is uniformly resampled to exactly 24 frames: long clips drop frames evenly and short clips repeat them.",
    facts: ["Exactly 24 sampled frames", "Input shape: 24 × 1 × 88 × 88", "Sliding mode uses a rolling 24-frame window"],
  },
  {
    title: "Normalize pixels",
    short: "Scale and standardize",
    tag: "MODEL INPUT",
    detail: "The grayscale pixels are converted from 0–255 integers to floating-point values from 0 to 1. The model then standardizes each pixel with the project’s grayscale mean (0.449) and standard deviation (0.226) before inference.",
    facts: ["Pixel values first scale to 0–1", "Then (pixel − 0.449) ÷ 0.226", "Batch shape: 1 × 24 × 1 × 88 × 88"],
  },
  {
    title: "CNN: ResNet-18",
    short: "Each frame → 512 features",
    tag: "SPATIAL FEATURES",
    detail: "The ResNet-18 CNN processes each of the 24 mouth frames independently. Its first convolution accepts one grayscale channel, and its final image-classification layer is removed. Each frame becomes a 512-dimensional feature vector describing its visual patterns.",
    facts: ["ResNet-18 processes one frame at a time", "512-dimensional vector per frame", "In Generation 1, CNN weights stayed frozen"],
  },
  {
    title: "BiLSTM: motion over time",
    short: "24 feature vectors → sequence",
    tag: "TEMPORAL FEATURES",
    detail: "The sequence of 24 feature vectors (24 × 512) goes into a trainable, two-layer bidirectional LSTM with 256 hidden units per direction. It looks at the sequence in both time directions so it can learn how the mouth changes, not just what one still frame looks like. The sequence is averaged over time before the phrase classifier.",
    facts: ["Trainable 2-layer BiLSTM", "256 hidden units in each direction", "Learns temporal patterns across the phrase"],
  },
  {
    title: "Classify a phrase",
    short: "Features → phrase scores",
    tag: "DENSE HEAD · SOFTMAX",
    detail: "A dropout layer and final linear classifier produce one score per phrase in the selected vocabulary. Softmax turns those scores into confidence values; the app ranks the top three. This ANN can only choose a phrase it was configured with, unlike the open-vocabulary Auto-AVSR model.",
    facts: ["One output class per configured phrase", "Top three guesses with confidence", "Confidence threshold is 0.60"],
  },
  {
    title: "Show, speak, or alert",
    short: "Top guess → response",
    tag: "APP OUTPUT",
    detail: "The app displays the best phrase and alternatives. In the ANN prototype, a result below the confidence threshold is marked low-confidence; a high-confidence emergency phrase can raise the alert and play the alarm. A confident phrase can also be spoken with text-to-speech.",
    facts: ["Low-confidence predictions are flagged", "Emergency classes can trigger an alert", "Optional text-to-speech output"],
  },
];

const AVSR_STEPS = [
  {
    title: "Capture a silent video",
    short: "Camera → clip",
    tag: "IN YOUR BROWSER",
    detail: "The current app records the camera stream with audio turned off. Its preview is mirrored for comfort, but the uploaded recording keeps its normal orientation. Recording stops at 14.5 seconds so it stays under the server’s 15-second limit.",
    facts: ["640 × 480 ideal camera size", "Video only; no audio track", "WebM or MP4 upload"],
  },
  {
    title: "Send the clip",
    short: "Clip → API",
    tag: "UPLOAD",
    detail: "When you press Stop, the browser sends the video to POST /transcribe. It also sends up to five recent conversation messages as text context for the optional correction step.",
    facts: ["One video file per request", "Recent context is text", "The API checks that the upload is not empty"],
  },
  {
    title: "Standardize the video",
    short: "Video → 25 fps",
    tag: "FFMPEG",
    detail: "The current real backend converts the upload to an H.264 MP4 at 25 frames per second, removes audio, and checks that the clip is between 0.5 and 15 seconds.",
    facts: ["25 frames per second", "H.264 MP4 · no audio", "0.5–15 second duration"],
  },
  {
    title: "Find face and mouth",
    short: "Frames → mouth video",
    tag: "MEDIAPIPE",
    detail: "MediaPipe detects the face and landmarks across frames. The AVSR data loader uses those landmarks to prepare the mouth-region video that the visual speech model reads.",
    facts: ["Face landmarks across frames", "Mouth-region video for the model", "No face → clear retry message"],
  },
  {
    title: "Read lip movements",
    short: "Mouth video → words",
    tag: "AUTO-AVSR",
    detail: "The current real backend runs the visual-only Auto-AVSR model. Beam-search decoding with an English language model produces up to five ranked text guesses. This pipeline does not use the prototype’s explicit grayscale 88 × 88 crop step.",
    facts: ["Visual-only; no speech audio", "Open-vocabulary sentence decoding", "Up to five ranked guesses"],
  },
  {
    title: "Correct and show",
    short: "Guesses → sentence",
    tag: "OPTIONAL CORRECTION",
    detail: "If configured, an LLM receives the ranked text guesses and recent text context to choose a plausible guess or make a small repair. If unavailable, it falls back to the model’s top guess. The conversation shows the result and alternate guesses.",
    facts: ["Correction uses text, not the video", "Falls back to the top model guess", "You can choose an alternate guess"],
  },
];

export default function HowItWorks() {
  const [pipelineId, setPipelineId] = useState("ann");
  const [selected, setSelected] = useState(0);
  const steps = pipelineId === "ann" ? ANN_STEPS : AVSR_STEPS;
  const step = steps[selected];

  function selectPipeline(id) {
    setPipelineId(id);
    setSelected(0);
  }

  return (
    <div className="how-page">
      <section className="mcard how-hero">
        <div className="how-hero-copy">
          <span className="how-kicker">BEHIND THE SCENES</span>
          <h2>From lip movement to text</h2>
          <p>Choose the model and follow the frames all the way through to the predicted phrase.</p>
        </div>
        <div className="how-hero-orbit" aria-hidden="true"><span>VIDEO</span><b>→</b><span>TEXT</span></div>
      </section>

      <section className="mcard flow-card">
        <div className="how-model-tabs" role="tablist" aria-label="Model pipeline">
          <button id="pipeline-ann" role="tab" aria-selected={pipelineId === "ann"} className={pipelineId === "ann" ? "active" : ""} onClick={() => selectPipeline("ann")}>ANN prototype <small>ResNet-18 + BiLSTM</small></button>
          <button id="pipeline-avsr" role="tab" aria-selected={pipelineId === "avsr"} className={pipelineId === "avsr" ? "active" : ""} onClick={() => selectPipeline("avsr")}>Current app <small>Auto-AVSR</small></button>
        </div>

        <div className="how-section-heading"><div><span className="how-kicker">{pipelineId === "ann" ? "CNN + TEMPORAL ANN" : "OPEN-VOCABULARY AVSR"}</span><h2>{pipelineId === "ann" ? "The full prototype pipeline" : "The current app pipeline"}</h2></div><span className="flow-read-direction">Select a step for detail →</span></div>
        <div className={`flow-grid ${steps.length > 6 ? "many-steps" : ""}`} aria-label="Lip-reading pipeline">
          {steps.map((item, index) => (
            <button key={item.title} className={`flow-step ${selected === index ? "selected" : ""}`} onClick={() => setSelected(index)} aria-pressed={selected === index} aria-label={`Step ${index + 1}: ${item.title}`}>
              <span className="flow-node">{String(index + 1).padStart(2, "0")}</span>
              <span className="flow-step-copy"><strong>{item.title}</strong><small>{item.short}</small></span>
              {index < steps.length - 1 && <span className="flow-arrow" aria-hidden="true">›</span>}
            </button>
          ))}
        </div>

        <div className="step-detail" aria-live="polite">
          <div className="step-detail-index">STEP {String(selected + 1).padStart(2, "0")} <span>·</span> {step.tag}</div>
          <div className="step-detail-body"><div><h3>{step.title}</h3><p>{step.detail}</p></div><ul>{step.facts.map((fact) => <li key={fact}>{fact}</li>)}</ul></div>
        </div>
      </section>

      <section className="how-two-cards">
        <article className="mcard how-info-card">
          <span className="how-kicker">{pipelineId === "ann" ? "YES — THIS PIPELINE USES GRAYSCALE" : "THIS MODEL PATH IS DIFFERENT"}</span>
          <h2>{pipelineId === "ann" ? "Color frame in, grayscale mouth crop out" : "Auto-AVSR keeps the video sequence"}</h2>
          <p>{pipelineId === "ann" ? "The prototype uses color frames to locate the lips, then converts each frame to grayscale before taking the 88 × 88 mouth crop. The ResNet-18 input is one grayscale channel." : "The current Auto-AVSR backend uses its face detector and data loader to prepare the mouth video sequence. Its implementation does not use the prototype’s explicit grayscale 88 × 88 crop path."}</p>
          <div className="format-chips">{(pipelineId === "ann" ? ["COLOR FRAME", "GRAYSCALE", "88 × 88 CROP"] : ["VIDEO SEQUENCE", "FACE LANDMARKS", "AUTO-AVSR"]).map((item) => <span key={item}>{item}</span>)}</div>
        </article>
        <article className="mcard how-info-card">
          <span className="how-kicker">{pipelineId === "ann" ? "ANN OUTPUT" : "CURRENT APP OUTPUT"}</span>
          <h2>{pipelineId === "ann" ? "A fixed list of phrases" : "Several possible sentences"}</h2>
          {pipelineId === "ann" ? (
            <><p>The classifier scores only the phrases in its configured class list, then returns the top three with confidence. It cannot produce a phrase outside that list.</p><div className="guess-stack" aria-label="Example ranked phrase classes"><span><b>1</b> I need water</span><span><b>2</b> I need the bathroom</span><span><b>3</b> Call for help</span></div></>
          ) : (
            <><p>The current model returns up to five ranked text guesses. The optional correction step uses those guesses and recent text context.</p><div className="guess-stack" aria-label="Example ranked guesses"><span><b>1</b> can i have some water</span><span><b>2</b> can i half some water</span><span><b>3</b> can i have some wader</span></div></>
          )}
        </article>
      </section>

      {pipelineId === "ann" && (
        <section className="mcard viva-card">
          <span className="how-kicker">VIVA SUMMARY · GENERATION 1</span>
          <p>“We used ResNet-18 as a frozen CNN feature extractor. It converted each mouth-frame crop into a 512-dimensional feature vector. The trainable, two-layer BiLSTM learned temporal patterns across those features, and a classifier selected a phrase from our configured vocabulary.”</p>
        </section>
      )}
    </div>
  );
}

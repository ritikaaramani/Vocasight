import { useState } from "react";
import StepArt from "./HowItWorksArt.jsx";

const ANN_STEPS = [
  {
    title: "Camera frames",
    short: "640 × 480 webcam",
    tag: "BROWSER · WEBSOCKET",
    detail: "A video is really a fast series of still photos. The browser takes about 15 photos a second from your webcam and sends each one to the backend.",
    why: "Lip reading needs movement. One photo shows a mouth shape; a series shows how it changes.",
    like: "A flip book: each page is still, but together the pages move.",
    input: "Live webcam video",
    output: "A stream of color photos",
    facts: ["640 × 480 pixels per photo, no sound", "Sent as JPEGs over a WebSocket, one after another"],
    art: "A webcam view of a face turns into a series of still photos, about 15 every second.",
  },
  {
    title: "Find the lips",
    short: "MediaPipe landmarks",
    tag: "FACE MESH",
    detail: "A ready-made tool, MediaPipe Face Mesh, finds the face and places dots around the lips. The app draws a square around those dots, with some space on each side, and ignores the rest of the photo.",
    why: "Hair, glasses and background say nothing about the words. Removing them lets the model focus on the mouth.",
    like: "Zooming in on the lips and following them if the head moves.",
    input: "One full photo",
    output: "The position of a square around the mouth",
    facts: ["The square is the lip width plus 60% extra", "If the face is missing in over half the frames, the app asks you to try again"],
    art: "Dots mark the lips on a face. A dashed square around them is enlarged to show only the mouth.",
  },
  {
    title: "Convert to grayscale",
    short: "Mouth → gray crop",
    tag: "OPENCV PREPROCESSING",
    detail: "The mouth square is turned from color to shades of gray, then shrunk to a small picture 88 pixels wide and 88 pixels tall.",
    why: "Lip reading depends on shape, not color. Gray needs one number per pixel instead of three, so there is less to process.",
    like: "A small black-and-white photocopy that still shows the mouth shape clearly.",
    input: "Color mouth square",
    output: "88 × 88 gray picture",
    facts: ["88 × 88 = 7,744 pixels", "One brightness value per pixel, from 0 (black) to 255 (white)"],
    art: "The same mouth shown in color, then in gray, then as a grid of small gray squares.",
  },
  {
    title: "Build a 24-frame clip",
    short: "Trim · fill · resample",
    tag: "TEMPORAL PREPROCESSING",
    detail: "People speak at different speeds, so recordings have different lengths. The app cuts the still parts at the start and end, then picks 24 pictures at even gaps. If a recording is short, some pictures are repeated.",
    why: "Every clip reaches the model at the same length, whether the phrase was said quickly or slowly.",
    like: "Summing up any film, long or short, in exactly 24 snapshots.",
    input: "Any number of gray pictures",
    output: "Exactly 24, in order",
    facts: ["If the face is lost for a moment, the last good picture is reused", "Continuous mode skips the trimming and uses the latest 24 frames"],
    art: "36 recorded frames: the still ones at each end are cut, and 24 evenly spaced frames are kept.",
  },
  {
    title: "Normalize pixels",
    short: "Scale and standardize",
    tag: "MODEL INPUT",
    detail: "To a computer, a gray picture is a grid of brightness numbers. This step rescales them: first to between 0 and 1, then so that a typical gray sits near zero. Darker pixels become negative and brighter ones positive.",
    why: "The CNN was first trained on numbers in this range. Giving it the same range helps it recognize patterns properly.",
    like: "Converting inches to centimeters before using a metric ruler: the picture is the same, only the units change.",
    input: "Brightness from 0 to 255",
    output: "Small numbers around zero",
    facts: ["Step 1: pixel ÷ 255", "Step 2: (value − 0.449) ÷ 0.226"],
    art: "A 3 by 3 block of pixels shown three times: raw brightness, divided by 255, and centered on zero.",
  },
  {
    title: "CNN: ResNet-18",
    short: "Each frame → 512 features",
    tag: "SPATIAL FEATURES",
    detail: "A CNN is a network that looks for patterns in pictures. Early layers pick up simple things like edges; later layers combine them into larger patterns. It looks at each of the 24 pictures separately and describes each one with 512 numbers.",
    why: "Thousands of raw pixels are hard to compare. A short description of what the mouth looks like is much easier to work with.",
    like: "Describing a face to a friend: you mention the key features, not every tiny dot.",
    input: "24 gray pictures",
    output: "24 descriptions, 512 numbers each",
    facts: ["ResNet-18 has 18 layers and was pretrained on everyday photos (ImageNet)", "Its weights were frozen, meaning we used it without training it further"],
    art: "One mouth picture passes through layers that find edges, shapes and patterns, ending as 512 numbers.",
  },
  {
    title: "BiLSTM: motion over time",
    short: "24 feature vectors → sequence",
    tag: "TEMPORAL FEATURES",
    detail: "An LSTM is a network with a memory: it reads the 24 descriptions in order and remembers what came before. “Bi” means two directions, so one pass reads first to last and another reads last to first. The results are averaged into one summary.",
    why: "The CNN sees only single pictures. This step learns the movement, such as lips closing and then opening wide.",
    like: "Understanding a sentence by its word order, not by looking at each word alone.",
    input: "24 descriptions in order",
    output: "One summary of the whole movement",
    facts: ["2 layers, 256 memory units in each direction", "This is the part we trained, together with the final classifier"],
    art: "Six mouth pictures in a row are read from first to last and from last to first, then merged into one summary.",
  },
  {
    title: "Classify a phrase",
    short: "Features → phrase scores",
    tag: "DENSE HEAD · SOFTMAX",
    detail: "The model compares the movement summary with every phrase it knows and gives each a score. The scores are turned into percentages, and the highest one is the best guess.",
    why: "This turns numbers into words. The model can only choose from its list, so it can never produce a new sentence.",
    like: "A multiple-choice question: pick the best option and say how sure you are.",
    input: "One movement summary",
    output: "Top 3 phrases with percentages",
    facts: ["One linear layer gives the scores; softmax makes them add up to 100%", "A guess needs at least 60% to count as confident"],
    art: "Example bar chart: I need water has 78 percent, above the 60 percent line. Other phrases score far lower.",
  },
  {
    title: "Show, speak, or alert",
    short: "Top guess → response",
    tag: "APP OUTPUT",
    detail: "The app shows the best guess and the alternatives. If it is confident, it also says the phrase aloud. If not, it marks the guess as “not sure”. A confident emergency phrase sets off an alert and an alarm.",
    why: "A wrong guess can mislead people, so the app is open about doubt and raises the alarm only when it is confident.",
    like: "A careful interpreter who speaks up when sure and says so when not.",
    input: "Best phrase and its percentage",
    output: "Text, speech or an alarm",
    facts: ["Below 60%: marked “not sure” and not spoken", "Emergency phrases: Call for help, Call someone, I'm in pain"],
    art: "Three examples: a confident phrase is shown and spoken, an unsure one is marked not sure, and a confident emergency phrase triggers an alarm.",
  },
];

export default function HowItWorks() {
  const [selected, setSelected] = useState(0);
  const step = ANN_STEPS[selected];

  return (
    <div className="how-page">
      <section className="mcard how-hero">
        <div className="how-hero-copy">
          <span className="how-kicker">BEHIND THE SCENES</span>
          <h2>From lip movement to text</h2>
          <p>Follow each frame from the webcam through the CNN, temporal model, and phrase classifier.</p>
        </div>
        <div className="how-hero-orbit" aria-hidden="true"><span>VIDEO</span><b>→</b><span>TEXT</span></div>
      </section>

      <section className="mcard flow-card">
        <div className="how-section-heading"><div><span className="how-kicker">GENERATION 1 · CNN + TEMPORAL ANN</span><h2>The full prototype pipeline</h2></div><span className="flow-read-direction">Select a step for detail →</span></div>
        <div className="flow-grid many-steps" aria-label="ANN lip-reading pipeline">
          {ANN_STEPS.map((item, index) => (
            <button key={item.title} className={`flow-step ${selected === index ? "selected" : ""}`} onClick={() => setSelected(index)} aria-pressed={selected === index} aria-label={`Step ${index + 1}: ${item.title}`}>
              <span className="flow-node">{String(index + 1).padStart(2, "0")}</span>
              <span className="flow-step-copy"><strong>{item.title}</strong><small>{item.short}</small></span>
              {index < ANN_STEPS.length - 1 && <span className="flow-arrow" aria-hidden="true">›</span>}
            </button>
          ))}
        </div>

        <div className="step-detail" aria-live="polite">
          <div className="step-detail-index">STEP {String(selected + 1).padStart(2, "0")} <span>·</span> {step.tag}</div>
          <div className="step-detail-body">
            <StepArt index={selected} label={step.art} />
            <div className="step-copy">
              <h3>{step.title}</h3>
              <p>{step.detail}</p>
              <h4>Why it matters</h4>
              <p>{step.why}</p>
              <h4>Think of it like</h4>
              <p>{step.like}</p>
            </div>
          </div>
          <div className="step-extra">
            <dl><div><dt>Goes in</dt><dd>{step.input}</dd></div><span aria-hidden="true">→</span><div><dt>Comes out</dt><dd>{step.output}</dd></div></dl>
            <div><h4>Technical details</h4><ul>{step.facts.map((fact) => <li key={fact}>{fact}</li>)}</ul></div>
          </div>
        </div>
        <div className="step-nav">
          <button onClick={() => setSelected(selected - 1)} disabled={selected === 0}>← Previous</button>
          <span>Step {selected + 1} of {ANN_STEPS.length}</span>
          <button onClick={() => setSelected(selected + 1)} disabled={selected === ANN_STEPS.length - 1}>Next →</button>
        </div>
      </section>
    </div>
  );
}

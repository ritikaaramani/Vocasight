// Drawings for the "How it works" steps, one per step, in step order.
// Drawn in code (no photos of real people). Scores and pixel values are examples.

const INK = "#1e1a2e";
const MUTED = "#58526c";
const ACCENT = "#9b5de5";
const DEEP = "#6c3fc4";
const TINT = "#efe7fb";
const LINE = "#d3c0ee";
const COLOR = { skin: "#f3cdb4", lip: "#d9647a", inside: "#4a1f33" };
const GRAY = { skin: "#d0d0d0", lip: "#878787", inside: "#2b2b2b" };

function Label({ x, y, children, size = 12, color = MUTED, weight = 600, anchor = "middle" }) {
  return <text x={x} y={y} fontSize={size} fill={color} fontWeight={weight} textAnchor={anchor}>{children}</text>;
}

function Arrow({ x1, y1, x2, y2, color = ACCENT }) {
  const angle = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
  return (
    <g stroke={color} strokeWidth="2.5" fill="none" strokeLinecap="round" strokeLinejoin="round">
      <path d={`M${x1} ${y1}L${x2} ${y2}`} />
      <path d="M-6 -5L0 0L-6 5" transform={`translate(${x2} ${y2}) rotate(${angle})`} />
    </g>
  );
}

// Lips 60 units wide, centred on 0,0. open: 0 (closed) to 1 (wide open).
function Mouth({ open = 0.5, tone = COLOR }) {
  const low = 15 + open * 16;
  return (
    <g>
      <path d={`M-30 0C-18 -16 -8 -14 0 -10C8 -14 18 -16 30 0C18 ${low} -18 ${low} -30 0Z`} fill={tone.lip} />
      <ellipse cx="0" cy={1 + open * 2} rx="21" ry={1 + open * 7} fill={tone.inside} />
    </g>
  );
}

// Square mouth crop. Lips fill 60 of 96 units, matching the pipeline's 60% padding.
function Patch({ x, y, size, open, tone = COLOR, opacity = 1 }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${size / 96})`} opacity={opacity}>
      <rect width="96" height="96" rx="8" fill={tone.skin} />
      <g transform="translate(48 46)"><Mouth open={open} tone={tone} /></g>
    </g>
  );
}

// Brightness (0-255) of the drawn mouth at a point of the 96-unit patch.
function brightness(px, py, open = 0.6) {
  const x = px - 48;
  const y = py - 46;
  if ((x / 21) ** 2 + ((y - 1 - open * 2) / (1 + open * 7)) ** 2 < 1) return 42;
  if ((x / 30) ** 2 + ((y - open * 3) / (12 + open * 6)) ** 2 < 1) return 128;
  return Math.round(214 - Math.abs(x) * 0.35 - Math.abs(y) * 0.2);
}

function Pixels({ x, y, size, n }) {
  const cell = size / n;
  return Array.from({ length: n * n }, (_, i) => {
    const col = i % n;
    const row = Math.floor(i / n);
    const v = brightness(((col + 0.5) * 96) / n, ((row + 0.5) * 96) / n);
    return <rect key={i} x={x + col * cell} y={y + row * cell} width={cell} height={cell} fill={`rgb(${v},${v},${v})`} stroke="#fff" strokeWidth="0.5" />;
  });
}

function Face({ marked = false, open = 0.6 }) {
  const dots = Array.from({ length: 16 }, (_, i) => {
    const a = (i / 16) * Math.PI * 2;
    return <circle key={i} cx={Math.cos(a) * 30} cy={2 + Math.sin(a) * 14} r="2" fill={DEEP} stroke="#fff" strokeWidth="0.6" />;
  });
  return (
    <g>
      <path d="M-64 -10C-70 -92 70 -92 64 -10V20H-64Z" fill="#4b3a5e" />
      <rect x="-20" y="60" width="40" height="34" fill="#e6b99d" />
      <ellipse rx="54" ry="72" fill={COLOR.skin} />
      <path d="M-56 -14C-60 -98 60 -98 56 -14C34 -36 -14 -36 -56 -14Z" fill="#4b3a5e" />
      <circle cx="-21" cy="-8" r="4.5" fill={INK} />
      <circle cx="21" cy="-8" r="4.5" fill={INK} />
      <path d="M0 -2L-5 14H4" fill="none" stroke="#d9a287" strokeWidth="2.5" strokeLinecap="round" />
      <g transform="translate(0 38) scale(0.7)">
        <Mouth open={open} />
        {marked && dots}
        {marked && <rect x="-48" y="-46" width="96" height="96" fill="none" stroke={ACCENT} strokeWidth="4" strokeDasharray="8 5" />}
      </g>
    </g>
  );
}

function CameraArt() {
  return (
    <>
      <rect x="22" y="42" width="180" height="150" rx="14" fill={INK} />
      <rect x="31" y="51" width="162" height="132" rx="7" fill="#e6ecf8" />
      <svg x="31" y="51" width="162" height="132" viewBox="-81 -78 162 132"><Face /></svg>
      <circle cx="112" cy="46.5" r="2.5" fill="#7ce0a5" />
      <path d="M6 206H218L206 194H18Z" fill="#8f86a5" />
      <Label x={112} y={230}>Your webcam</Label>
      <Arrow x1={216} y1={118} x2={250} y2={118} />
      {[0, 0.4, 1, 0.6].map((open, i) => {
        const x = 262 + (i % 2) * 84;
        const y = 54 + Math.floor(i / 2) * 66;
        return (
          <g key={open}>
            <rect x={x} y={y} width="78" height="60" rx="7" fill="#e6ecf8" stroke={LINE} strokeWidth="2" />
            <svg x={x + 1} y={y + 1} width="76" height="58" viewBox="-100 -78 200 152"><Face open={open} /></svg>
          </g>
        );
      })}
      <Label x={344} y={214} color={INK} size={13} weight={700}>A series of still photos</Label>
      <Label x={344} y={232}>about 15 every second</Label>
    </>
  );
}

function FindLipsArt() {
  return (
    <>
      <g transform="translate(112 124) scale(1.18)"><Face marked /></g>
      <path d="M152 129L262 62M152 209L262 202" stroke={LINE} strokeWidth="2" strokeDasharray="5 4" />
      <Patch x={262} y={62} size={140} open={0.6} />
      <rect x="262" y="62" width="140" height="140" rx="10" fill="none" stroke={ACCENT} strokeWidth="3" />
      <Label x={332} y={228} color={INK} size={13} weight={700}>Only this square is kept</Label>
      <Label x={332} y={246}>eyes, hair, background: gone</Label>
      <Label x={112} y={262}>Dots mark the lips</Label>
    </>
  );
}

function GrayscaleArt() {
  return (
    <>
      <Patch x={14} y={72} size={110} open={0.6} />
      <Arrow x1={134} y1={127} x2={158} y2={127} />
      <Patch x={168} y={72} size={110} open={0.6} tone={GRAY} />
      <Arrow x1={288} y1={127} x2={312} y2={127} />
      <Pixels x={320} y={72} size={110} n={22} />
      <Label x={69} y={206} color={INK} weight={700}>1. Color</Label>
      <Label x={223} y={206} color={INK} weight={700}>2. Gray</Label>
      <Label x={375} y={206} color={INK} weight={700}>3. Small squares</Label>
      <Label x={375} y={223} size={11}>88 across, 88 down</Label>
      <Label x={375} y={238} size={11}>(fewer drawn here)</Label>
    </>
  );
}

function ClipArt() {
  // 36 captured frames; 4 still ones cut from each end; 28 left, resampled evenly to 24.
  const captured = 36;
  const cut = 4;
  const left = captured - cut * 2;
  const topX = (i) => 14 + i * 11.5;
  const bottomX = (i) => 38 + i * 15.3;
  return (
    <>
      <Label x={14} y={26} anchor="start" color={INK} size={13} weight={700}>Recorded: 36 frames in this example</Label>
      {Array.from({ length: captured }, (_, i) => {
        const still = i < cut || i >= captured - cut;
        return <rect key={i} x={topX(i)} y="54" width="9.5" height="36" rx="2" fill={still ? "#d8d4e0" : ACCENT} />;
      })}
      <Label x={14} y={45} anchor="start" size={11}>lips still: cut</Label>
      <Label x={426} y={45} anchor="end" size={11}>lips still: cut</Label>
      {Array.from({ length: 24 }, (_, i) => {
        const source = cut + Math.round((i * (left - 1)) / 23);
        return (
          <g key={i}>
            <path d={`M${topX(source) + 4.75} 92L${bottomX(i) + 6.5} 172`} stroke={LINE} strokeWidth="1.3" />
            <rect x={bottomX(i)} y="174" width="13" height="40" rx="3" fill={DEEP} />
          </g>
        );
      })}
      <Label x={220} y={238} color={INK} size={13} weight={700}>Sent to the model: always 24 frames</Label>
      <Label x={220} y={256} size={11}>picked at even gaps from start to end</Label>
    </>
  );
}

function NormalizeArt() {
  const pixels = [205, 128, 201, 128, 42, 128, 198, 128, 203];
  const stages = [
    { title: "Raw brightness", note: "0 to 255", show: (v) => v },
    { title: "Divide by 255", note: "0 to 1", show: (v) => (v / 255).toFixed(2) },
    { title: "Center on zero", note: "dark −, bright +", show: (v) => ((v / 255 - 0.449) / 0.226).toFixed(1).replace("-", "−") },
  ];
  return stages.map((stage, s) => {
    const x = 12 + s * 153;
    return (
      <g key={stage.title}>
        {pixels.map((v, i) => {
          const cx = x + (i % 3) * 37;
          const cy = 76 + Math.floor(i / 3) * 37;
          return (
            <g key={i}>
              <rect x={cx} y={cy} width="35" height="35" rx="5" fill={`rgb(${v},${v},${v})`} />
              <Label x={cx + 17.5} y={cy + 22} color={v > 100 ? INK : "#fff"} weight={700}>{stage.show(v)}</Label>
            </g>
          );
        })}
        {s < 2 && <Arrow x1={x + 117} y1={130} x2={x + 144} y2={130} />}
        <Label x={x + 54} y={212} color={INK} weight={700}>{stage.title}</Label>
        <Label x={x + 54} y={229} size={11}>{stage.note}</Label>
      </g>
    );
  });
}

function CnnArt() {
  const layers = [
    { x: 122, size: 66, n: 8, title: "Edges" },
    { x: 218, size: 52, n: 5, title: "Shapes" },
    { x: 300, size: 38, n: 3, title: "Patterns" },
  ];
  return (
    <>
      <Patch x={10} y={88} size={80} open={0.6} tone={GRAY} />
      <Label x={50} y={196} color={INK} weight={700}>One frame</Label>
      <Arrow x1={96} y1={128} x2={114} y2={128} />
      {layers.map((layer, l) => {
        const y = 122 - layer.size / 2;
        const cell = layer.size / layer.n;
        return (
          <g key={layer.title}>
            {[12, 6].map((d) => <rect key={d} x={layer.x + d} y={y + d} width={layer.size} height={layer.size} fill={TINT} stroke={LINE} />)}
            <rect x={layer.x} y={y} width={layer.size} height={layer.size} fill="#fff" />
            {Array.from({ length: layer.n ** 2 }, (_, i) => (
              <rect key={i} x={layer.x + (i % layer.n) * cell} y={y + Math.floor(i / layer.n) * cell} width={cell} height={cell} fill={DEEP} opacity={0.12 + ((i * 7 + l * 3) % 10) / 13} />
            ))}
            <Label x={layer.x + layer.size / 2 + 5} y={196} color={INK} weight={700}>{layer.title}</Label>
            <Arrow x1={layer.x + layer.size + 16} y1={128} x2={layer.x + layer.size + 27} y2={128} />
          </g>
        );
      })}
      {Array.from({ length: 14 }, (_, i) => (
        <rect key={i} x="386" y={60 + i * 9.5} width="24" height="8" rx="2" fill={ACCENT} opacity={0.2 + ((i * 5) % 9) / 11} />
      ))}
      <Label x={398} y={213} color={INK} weight={700}>512</Label>
      <Label x={398} y={228} size={11}>numbers</Label>
      <Label x={214} y={222} size={11}>simple details → bigger patterns</Label>
    </>
  );
}

function LstmArt() {
  const opens = [0, 0.35, 0.9, 0.6, 0.15, 0.5];
  const x = (i) => 20 + i * 69;
  return (
    <>
      {opens.map((open, i) => (
        <g key={i}>
          <Patch x={x(i)} y={24} size={54} open={open} tone={GRAY} />
          <path d={`M${x(i) + 27} 80V188`} stroke={LINE} strokeWidth="1.5" />
          <circle cx={x(i) + 27} cy="112" r="10" fill={ACCENT} />
          <circle cx={x(i) + 27} cy="152" r="10" fill={DEEP} />
          {i < 5 && <Arrow x1={x(i) + 41} y1={112} x2={x(i) + 81} y2={112} />}
          {i < 5 && <Arrow x1={x(i) + 82} y1={152} x2={x(i) + 42} y2={152} color={DEEP} />}
        </g>
      ))}
      <rect x="164" y="87" width="112" height="14" fill="#fff" />
      <Label x={220} y={98} size={11} color={DEEP} weight={700}>reads first → last</Label>
      <rect x="164" y="127" width="112" height="14" fill="#fff" />
      <Label x={220} y={138} size={11} color={DEEP} weight={700}>reads last → first</Label>
      <rect x="47" y="188" width="346" height="7" rx="3.5" fill={LINE} />
      <Arrow x1={220} y1={198} x2={220} y2={216} />
      <rect x="112" y="222" width="216" height="32" rx="10" fill={TINT} stroke={LINE} />
      <Label x={220} y={243} color={DEEP} weight={700}>One summary of the movement</Label>
    </>
  );
}

function ClassifyArt() {
  const rows = [["I need water", 78], ["I need the bathroom", 11], ["I'm cold", 5], ["All other phrases", 6]];
  const x = (pct) => 150 + pct * 2.4;
  return (
    <>
      <Label x={x(60)} y={40} color={DEEP} weight={700}>60% needed to be sure</Label>
      {rows.map(([name, pct], i) => (
        <g key={name}>
          <Label x={140} y={79 + i * 44} anchor="end" color={INK} weight={i === 0 ? 800 : 500}>{name}</Label>
          <rect x="150" y={62 + i * 44} width="240" height="26" rx="7" fill={TINT} />
          <rect x="150" y={62 + i * 44} width={pct * 2.4} height="26" rx="7" fill={i === 0 ? ACCENT : "#c9b8e4"} />
          <Label x={x(pct) + 8} y={79 + i * 44} anchor="start" color={INK} weight={700}>{pct}%</Label>
        </g>
      ))}
      <path d={`M${x(60)} 48V226`} stroke={DEEP} strokeWidth="2" strokeDasharray="5 4" />
      <Label x={220} y={254} size={11}>Example scores. They always add up to 100%.</Label>
    </>
  );
}

function OutputArt() {
  const rows = [
    { name: "I need water", pct: "78%", result: "Shown and spoken", color: "#1f9d55", icon: <path d="M-8 -3H-4L2 -8V8L-4 3H-8ZM6 -5C9 -2 9 2 6 5" /> },
    { name: "I'm cold", pct: "41%", result: "Marked “not sure”", color: "#9a6b00", icon: <path d="M-4 -4C-4 -10 5 -10 5 -4C5 0 0 0 0 4M0 8V8.5" /> },
    { name: "Call for help", pct: "83%", result: "Alert and alarm", color: "#c92a2d", icon: <path d="M0 -8V2M0 7V7.5" /> },
  ];
  return rows.map((row, i) => {
    const y = 34 + i * 76;
    return (
      <g key={row.name}>
        <rect x="14" y={y} width="160" height="58" rx="13" fill="#fff" stroke={LINE} strokeWidth="1.5" />
        <Label x={28} y={y + 25} anchor="start" color={INK} size={13} weight={700}>{row.name}</Label>
        <Label x={28} y={y + 43} anchor="start">{row.pct} confident</Label>
        <Arrow x1={184} y1={y + 29} x2={214} y2={y + 29} />
        <rect x="224" y={y} width="202" height="58" rx="13" fill="#fff" stroke={row.color} strokeWidth="2" />
        <circle cx="253" cy={y + 29} r="16" fill={row.color} />
        <g transform={`translate(253 ${y + 29})`} fill="none" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">{row.icon}</g>
        <Label x={279} y={y + 34} anchor="start" color={INK} size={13} weight={700}>{row.result}</Label>
      </g>
    );
  });
}

const ART = [CameraArt, FindLipsArt, GrayscaleArt, ClipArt, NormalizeArt, CnnArt, LstmArt, ClassifyArt, OutputArt];

export default function StepArt({ index, label }) {
  const Art = ART[index];
  return <svg className="step-art" viewBox="0 0 440 280" role="img" aria-label={label}><Art /></svg>;
}

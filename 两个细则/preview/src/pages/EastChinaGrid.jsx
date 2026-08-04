import { useState, useMemo } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, Area, AreaChart, ComposedChart, Bar, ResponsiveContainer, Cell, ReferenceArea } from "recharts";

// Generate simulated power data with deliberate outlier cluster
function generatePowerData() {
  const data = [];
  const PN = 100;
  const rng = (s) => { s = Math.sin(s) * 10000; return s - Math.floor(s); };
  let s = 42;

  for (let i = 0; i < 96; i++) {
    const hour = i * 0.25;
    const sunAngle = Math.max(0, Math.sin((hour - 6) * Math.PI / 12));
    const cloudNoise = (rng(s++) - 0.5) * 12;
    let actual = Math.max(0, sunAngle * 82 + cloudNoise);
    let predError = (rng(s++) - 0.5) * 14 + Math.sin(i * 0.3) * 3;
    let predicted = Math.max(0, sunAngle * 82 + predError * 0.5);

    // Inject outlier: sudden cloud at 11:00-12:30 (i=44..50)
    if (i >= 44 && i <= 50) {
      actual = actual * 0.25;
    }

    const dev = (actual - predicted) / PN;
    const absDev = Math.abs(dev);
    const devSq = dev * dev;

    const hh = Math.floor(hour);
    const mm = Math.round((hour % 1) * 60);
    data.push({
      index: i,
      hour: `${hh.toString().padStart(2,'0')}:${mm.toString().padStart(2,'0')}`,
      hourNum: hour,
      actual: Math.round(actual * 100) / 100,
      predicted: Math.round(predicted * 100) / 100,
      dev: Math.round(dev * 10000) / 10000,
      absDev: Math.round(absDev * 10000) / 10000,
      devSq: Math.round(devSq * 100000) / 100000,
      isOutlier: i >= 44 && i <= 50,
    });
  }

  const n = data.length;
  const sumAbsDev = data.reduce((a, d) => a + d.absDev, 0);
  const sumDevSq = data.reduce((a, d) => a + d.devSq, 0);
  const mae = sumAbsDev / n;
  const rmse = Math.sqrt(sumDevSq / n);
  const accMAE = (1 - mae) * 100;
  const accRMSE = (1 - rmse) * 100;

  return { data, mae, rmse, accMAE, accRMSE, PN, n };
}

const C = {
  bg: "#f5f5f7",
  card: "#ffffff",
  border: "#e5e7eb",
  text: "#1a1a2e",
  muted: "#6b7280",
  actual: "#059669",
  predicted: "#2563eb",
  devBar: "#d97706",
  devSqBar: "#dc2626",
  accent: "#7c3aed",
  grid: "#f0f0f0",
  red: "#dc2626",
  green: "#059669",
};

const MONO = "'JetBrains Mono', 'SF Mono', 'Menlo', monospace";
const SANS = "'Inter', -apple-system, sans-serif";

function Section({ title, sub, children }) {
  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "22px 26px", marginBottom: 22 }}>
      <h2 style={{ fontSize: 15, fontWeight: 700, color: C.text, margin: 0, fontFamily: SANS }}>{title}</h2>
      {sub && <p style={{ fontSize: 12, color: C.muted, margin: "4px 0 0", lineHeight: 1.5, fontFamily: SANS }}>{sub}</p>}
      <div style={{ marginTop: 16 }}>{children}</div>
    </div>
  );
}

function Formula({ children }) {
  return (
    <div style={{ background: "#f8f9fc", border: `1px solid ${C.border}`, borderRadius: 7, padding: "12px 16px", fontFamily: MONO, fontSize: 12.5, color: C.text, lineHeight: 1.9, overflowX: "auto", margin: "10px 0" }}>
      {children}
    </div>
  );
}

function Tag({ color, children }) {
  return (
    <span style={{ display: "inline-block", background: color + "14", color, border: `1px solid ${color}30`, borderRadius: 4, padding: "0 5px", fontSize: 11, fontFamily: MONO, fontWeight: 600, margin: "0 1px" }}>{children}</span>
  );
}

function Stat({ label, value, sub, color }) {
  return (
    <div style={{ background: "#f8f9fc", borderRadius: 7, padding: "11px 14px", textAlign: "center", border: `1px solid ${C.border}` }}>
      <div style={{ fontSize: 10, color: C.muted, marginBottom: 4, fontFamily: MONO }}>{label}</div>
      <div style={{ fontSize: 19, fontWeight: 700, color, fontFamily: MONO }}>{value}</div>
      {sub && <div style={{ fontSize: 9.5, color: C.muted, marginTop: 3, fontFamily: MONO }}>{sub}</div>}
    </div>
  );
}

function Tip({ bg, border, color, children }) {
  return (
    <div style={{ marginTop: 12, padding: "10px 14px", background: bg, border: `1px solid ${border}`, borderRadius: 7, fontSize: 12, color, lineHeight: 1.75, fontFamily: SANS }}>
      {children}
    </div>
  );
}

function ChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: "#fff", border: `1px solid ${C.border}`, borderRadius: 6, padding: "6px 10px", fontSize: 10.5, fontFamily: MONO, boxShadow: "0 2px 6px rgba(0,0,0,0.06)" }}>
      <div style={{ color: C.muted, marginBottom: 3 }}>{label}</div>
      {payload.map((p, i) => (
        <div key={i} style={{ color: p.color || p.stroke, marginBottom: 1 }}>
          {p.name}: <strong>{typeof p.value === 'number' ? p.value.toFixed(4) : p.value}</strong>
        </div>
      ))}
    </div>
  );
}

// ── Section 1: RMSE illustration ──
function RMSESection() {
  const { data, mae, rmse, accMAE, accRMSE, PN, n } = useMemo(() => generatePowerData(), []);

  return (
    <Section
      title="① 准确率计算：RMSE 的平方放大效应"
      sub={`模拟光伏电站 · Pn=${PN}MW · n=${n} · 11:00-12:30 注入突发遮云（预测未捕捉）`}
    >
      {/* Main curve */}
      <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, marginBottom: 4 }}>实际功率 vs 预测功率</div>
      <div style={{ width: "100%", height: 210 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 6, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} />
            <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} interval={7} stroke={C.grid} />
            <YAxis tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid} label={{ value: "MW", angle: -90, position: "insideLeft", style: { fill: C.muted, fontSize: 9 } }} />
            <Tooltip content={<ChartTip />} />
            <Legend wrapperStyle={{ fontSize: 10.5, fontFamily: MONO }} />
            <ReferenceArea x1="11:00" x2="12:45" fill="#fef2f2" fillOpacity={0.9} label={{ value: "⬇ 遮云", position: "insideTop", style: { fill: "#b91c1c", fontSize: 9, fontFamily: MONO } }} />
            <Line type="monotone" dataKey="actual" name="实际 Ppi" stroke={C.actual} strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="predicted" name="预测 Pmi" stroke={C.predicted} strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Side-by-side: |dev| vs dev² */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginTop: 16 }}>
        <div>
          <div style={{ fontSize: 10.5, color: C.devBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>|偏差| / Pn — 线性</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 6, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} interval={11} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} stroke={C.grid} />
                <Tooltip content={<ChartTip />} />
                <Bar dataKey="absDev" name="|dev|/Pn" barSize={3.5}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devBar} fillOpacity={d.isOutlier ? 0.85 : 0.5} />)}
                </Bar>
                <ReferenceLine y={mae} stroke={C.devBar} strokeDasharray="4 3" strokeWidth={1.5}
                  label={{ value: `MAE=${(mae*100).toFixed(2)}%`, position: "right", style: { fill: C.devBar, fontSize: 8, fontFamily: MONO, fontWeight: 700 } }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 10.5, color: C.devSqBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>(偏差/Pn)² — 平方放大</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 6, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} interval={11} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} stroke={C.grid} />
                <Tooltip content={<ChartTip />} />
                <Bar dataKey="devSq" name="(dev/Pn)²" barSize={3.5}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devSqBar} fillOpacity={d.isOutlier ? 0.85 : 0.4} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <Tip bg="#fef2f2" border="#fecaca" color="#991b1b">
        <strong>红色区域（11:00-12:30）：</strong>遮云导致实际出力骤降，预测未捕捉。左图 |偏差| 约为其他时刻的 3-5 倍，右图平方后膨胀为 <strong>9-25 倍</strong>。RMSE 的本质：少数大偏差点主导最终得分，无法被多数准确时刻稀释。
      </Tip>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 10, marginTop: 14 }}>
        <Stat label="MAE" value={`${(mae*100).toFixed(2)}%`} sub="Σ|dev|/n" color={C.devBar} />
        <Stat label="RMSE" value={`${(rmse*100).toFixed(2)}%`} sub="√(Σdev²/n)" color={C.devSqBar} />
        <Stat label="λ (若用MAE)" value={`${accMAE.toFixed(1)}%`} sub="1 − MAE" color={C.green} />
        <Stat label="λ (RMSE·实际)" value={`${accRMSE.toFixed(1)}%`} sub="1 − RMSE" color={C.red} />
      </div>

      <Formula>
        <div>λ = (1 − <span style={{color:C.red}}>√</span>( <span style={{color:C.accent}}>1/n</span> · Σ( (<Tag color={C.actual}>Ppi</Tag> − <Tag color={C.predicted}>Pmi</Tag>) / <Tag color={C.text}>Pn</Tag> )<span style={{color:C.red}}>²</span> )) × 100%</div>
        <div style={{ marginTop: 6, fontSize: 10.5, color: C.muted }}>
          <Tag color={C.actual}>Ppi</Tag> i时刻实际功率　<Tag color={C.predicted}>Pmi</Tag> i时刻预测功率　<Tag color={C.text}>Pn</Tag> 当日开机容量　<span style={{color:C.accent}}>n</span>=96
        </div>
      </Formula>
    </Section>
  );
}

// ── Section 2: Comparison table ──
function CompTable() {
  const rows = [
    ["预测时域", "0~240h", "0~72h", "15min~4h"],
    ["上报频率", "每日2次", "每日2次", "每15min 1次"],
    ["Pmi 含义", "单次上报预测值", "单次上报预测值", "16次预测均值 ⬅"],
    ["λ 汇总", "20次λ取平均", "6次λ取平均", "直接算1次λ ⬅"],
    ["及格线·风电", "75%", "93%", "96%"],
    ["及格线·光伏", "80%", "95%", "97%"],
    ["考核系数 t", "0.02h", "0.09h", "0.09h"],
    ["漏报比例/次", "0.02%", "0.02%", "0.0005%"],
  ];
  const hlRows = [2, 3];

  return (
    <Section title="② 三种预测的参数差异" sub="公式相同，差异在于预测值来源、汇总逻辑和考核参数">
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr>
              {["", "中期", "短期", "超短期"].map((h, j) => (
                <th key={j} style={{ padding: "8px 10px", fontSize: 10.5, fontWeight: 700, fontFamily: MONO, textAlign: j === 0 ? "left" : "center", borderBottom: `2px solid ${C.border}`, color: [C.muted, C.accent, C.predicted, C.actual][j] }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} style={{ background: i % 2 ? "#f9fafb" : "transparent" }}>
                {r.map((c, j) => (
                  <td key={j} style={{
                    padding: "7px 10px", fontSize: 11, fontFamily: MONO,
                    color: j === 0 ? C.muted : (j === 3 && hlRows.includes(i)) ? C.red : C.text,
                    fontWeight: (j === 0 || (j === 3 && hlRows.includes(i))) ? 600 : 400,
                    textAlign: j === 0 ? "left" : "center",
                    borderBottom: `1px solid ${C.border}`,
                    background: (j === 3 && hlRows.includes(i)) ? "#fef2f208" : undefined,
                  }}>{c}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Tip bg="#fffbeb" border="#fde68a" color="#92400e">
        <strong>核心区别：</strong>中期/短期——多次独立算λ，再对λ取均值（平均"分数"）。超短期——对同一时刻的16次预测值取均值后只算1次λ（平均"答案"）。
      </Tip>
    </Section>
  );
}

// ── Section 3: Penalty calculator ──
function PenaltyCalc() {
  const [pt, setPt] = useState("solar_short");
  const [acc, setAcc] = useState(91);
  const [cap, setCap] = useState(100);
  const [price, setPrice] = useState(400);

  const cfgs = {
    solar_mid: { tgt: 80, t: 0.02, lbl: "光伏·中期", c: C.accent },
    solar_short: { tgt: 95, t: 0.09, lbl: "光伏·短期", c: C.predicted },
    solar_ultra: { tgt: 97, t: 0.09, lbl: "光伏·超短期", c: C.actual },
    wind_mid: { tgt: 75, t: 0.02, lbl: "风电·中期", c: C.accent },
    wind_short: { tgt: 93, t: 0.09, lbl: "风电·短期", c: C.predicted },
    wind_ultra: { tgt: 96, t: 0.09, lbl: "风电·超短期", c: C.actual },
  };

  const cfg = cfgs[pt];
  const gap = Math.max(0, cfg.tgt - acc);
  const daily = (gap / 100) * cap * cfg.t * price;
  const monthly = daily * 30;

  const curve = [];
  for (let a = Math.max(0, cfg.tgt - 30); a <= cfg.tgt + 2; a += 0.5) {
    curve.push({ accuracy: a, penalty: Math.round((Math.max(0, cfg.tgt - a) / 100) * cap * cfg.t * price * 100) / 100 });
  }

  return (
    <Section title="③ 罚款计算器" sub="切换预测类型，拖动参数查看每日考核费用">
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 16 }}>
        {Object.entries(cfgs).map(([k, v]) => (
          <button key={k} onClick={() => { setPt(k); if (acc >= v.tgt) setAcc(v.tgt - 4); }}
            style={{ padding: "4px 10px", fontSize: 10.5, fontFamily: MONO, fontWeight: pt === k ? 700 : 400, border: `1px solid ${pt === k ? v.c : C.border}`, background: pt === k ? v.c + "10" : "#fff", color: pt === k ? v.c : C.muted, borderRadius: 5, cursor: "pointer" }}>
            {v.lbl}
          </button>
        ))}
      </div>

      {[
        { l: "准确率 λ", v: acc, s: setAcc, min: Math.max(0, cfg.tgt - 30), max: cfg.tgt, step: 0.1, fmt: v => `${v.toFixed(1)}%`, ac: cfg.c },
        { l: "开机容量 Pn", v: cap, s: setCap, min: 10, max: 500, step: 10, fmt: v => `${v} MW`, ac: C.text },
        { l: "电价 C", v: price, s: setPrice, min: 200, max: 800, step: 10, fmt: v => `${v} ¥/MWh`, ac: C.text },
      ].map((x, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, width: 85, flexShrink: 0 }}>{x.l}</div>
          <input type="range" min={x.min} max={x.max} step={x.step} value={x.v} onChange={e => x.s(parseFloat(e.target.value))} style={{ flex: 1, accentColor: x.ac }} />
          <div style={{ fontSize: 12, color: C.text, fontFamily: MONO, fontWeight: 700, width: 80, textAlign: "right" }}>{x.fmt(x.v)}</div>
        </div>
      ))}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, margin: "16px 0" }}>
        <Stat label="缺口" value={`${gap.toFixed(1)}%`} sub="λ目标 − λ实际" color={gap > 0 ? C.red : C.green} />
        <Stat label="每日罚款" value={`¥${daily.toFixed(0)}`} color={daily > 0 ? C.red : C.green} />
        <Stat label="月估算 ×30" value={`¥${monthly.toLocaleString("zh-CN",{maximumFractionDigits:0})}`} color={monthly > 0 ? C.red : C.green} />
      </div>

      <div style={{ width: "100%", height: 190 }}>
        <ResponsiveContainer>
          <AreaChart data={curve} margin={{ top: 6, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} />
            <XAxis dataKey="accuracy" tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid}
              label={{ value: "准确率 λ (%)", position: "insideBottom", offset: -2, style: { fill: C.muted, fontSize: 9 } }} />
            <YAxis tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid}
              label={{ value: "元/日", angle: -90, position: "insideLeft", style: { fill: C.muted, fontSize: 9 } }} />
            <Tooltip content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              return (
                <div style={{ background: "#fff", border: `1px solid ${C.border}`, borderRadius: 5, padding: "5px 9px", fontSize: 10.5, fontFamily: MONO, boxShadow: "0 1px 4px rgba(0,0,0,0.06)" }}>
                  <div style={{ color: C.muted }}>λ={payload[0]?.payload?.accuracy}%</div>
                  <div style={{ color: C.red, fontWeight: 700 }}>¥{payload[0]?.value?.toFixed(0)}/日</div>
                </div>
              );
            }} />
            <ReferenceLine x={acc} stroke={cfg.c} strokeDasharray="4 3" strokeWidth={2} />
            <ReferenceLine x={cfg.tgt} stroke={C.green} strokeDasharray="4 3" strokeWidth={1}
              label={{ value: `及格 ${cfg.tgt}%`, position: "top", style: { fill: C.green, fontSize: 8.5, fontFamily: MONO } }} />
            <Area type="monotone" dataKey="penalty" stroke={C.red} fill={C.red} fillOpacity={0.08} strokeWidth={2} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <Formula>
        <div>F = (<Tag color={C.green}>λ目标</Tag> − <Tag color={C.red}>λ实际</Tag>) × <Tag color={C.text}>Pn</Tag> × <Tag color={C.accent}>t</Tag> × α × <Tag color={C.predicted}>C</Tag></div>
        <div style={{ marginTop: 5, fontSize: 10.5, color: C.muted }}>
          = ({cfg.tgt}% − {acc.toFixed(1)}%) × {cap}MW × {cfg.t}h × 1 × {price}¥/MWh = <span style={{ color: C.red, fontWeight: 700 }}>¥{daily.toFixed(2)}/日</span>
        </div>
      </Formula>

      <Tip bg="#fef2f2" border="#fecaca" color="#991b1b">
        月度封顶：中期 + 短期 + 超短期罚款之和 ≤ W当月 × 2% × C并网主体
      </Tip>
    </Section>
  );
}

// ── Section 4: Reporting + Exemption ──
function Misc() {
  return (
    <Section title="④ 漏报考核 & 免考核">
      <table style={{ width: "100%", borderCollapse: "collapse", marginBottom: 14 }}>
        <thead>
          <tr>
            {["情形", "K", "月上限"].map((h,j) => (
              <th key={j} style={{ padding: "7px 10px", fontSize: 10.5, fontWeight: 600, fontFamily: MONO, textAlign: "left", borderBottom: `2px solid ${C.border}`, color: C.muted }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[["中期/短期漏报·每次", "0.02%", "0.2%"], ["超短期漏报·每次", "0.0005%", "0.2%"], ["系统故障 >24h", "0.02%起 +0.02%/24h", "0.2%"]].map((r,i) => (
            <tr key={i} style={{ background: i%2 ? "#f9fafb" : "transparent" }}>
              {r.map((c,j) => (
                <td key={j} style={{ padding: "7px 10px", fontSize: 11, fontFamily: MONO, color: j===0?C.text:C.muted, borderBottom: `1px solid ${C.border}`, fontWeight: j===1?600:400 }}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ fontSize: 12, fontWeight: 600, color: C.text, fontFamily: SANS, marginBottom: 6 }}>免考核情形</div>
      {[["⚡","发电受限时段（电网限电）"],["🔧","经调度机构同意的系统检修"],["🌊","自然灾害等不可抗力"]].map(([ico,txt],i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 9, padding: "7px 11px", background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 6, fontSize: 11.5, fontFamily: SANS, color: "#166534", marginBottom: 5 }}>
          <span style={{ fontSize: 14 }}>{ico}</span>{txt}
        </div>
      ))}
    </Section>
  );
}

export default function App() {
  return (
    <div style={{ background: C.bg, minHeight: "100vh", padding: "24px 16px", fontFamily: SANS }}>
      <div style={{ maxWidth: 720, margin: "0 auto" }}>
        <div style={{ marginBottom: 22 }}>
          <h1 style={{ fontSize: 18, fontWeight: 800, color: C.text, margin: 0, fontFamily: SANS }}>华东电网 · 功率预测考核机制</h1>
          <p style={{ fontSize: 11.5, color: C.muted, margin: "5px 0 0" }}>依据《华东区域并网主体功率预测考核规范》</p>
        </div>
        <RMSESection />
        <CompTable />
        <PenaltyCalc />
        <Misc />
      </div>
    </div>
  );
}

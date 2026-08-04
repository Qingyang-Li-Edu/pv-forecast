import { useState, useMemo } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, Area, AreaChart, ComposedChart, Bar, ResponsiveContainer, Cell, ReferenceArea } from "recharts";

// Generate simulated solar power data with outlier cluster
function generatePowerData() {
  const data = [];
  const Cap = 100; // MW max operating capacity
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
    if (i >= 44 && i <= 50) actual = actual * 0.25;

    const d = Math.abs(actual - predicted);
    const hh = Math.floor(hour);
    const mm = Math.round((hour % 1) * 60);
    data.push({
      index: i, hour: `${hh.toString().padStart(2,'0')}:${mm.toString().padStart(2,'0')}`,
      actual: Math.round(actual * 100) / 100,
      predicted: Math.round(predicted * 100) / 100,
      d, d2: d * d, d3: d * d * d,
      isOutlier: i >= 44 && i <= 50,
    });
  }

  const n = data.length;
  const sumD = data.reduce((a, x) => a + x.d, 0);
  const sumD2 = data.reduce((a, x) => a + x.d2, 0);
  const sumD3 = data.reduce((a, x) => a + x.d3, 0);

  // Standard RMSE
  const rmse = Math.sqrt(sumD2 / n) / Cap;
  const accRMSE = (1 - rmse) * 100;

  // North China weighted formula: sqrt(sumD3 / sumD) / Cap
  // wi = |di| / Σ|di|, so Σ(di²·wi) = Σ|di|³/Σ|di|, no extra /n
  const weightedErr = Math.sqrt(sumD3 / sumD) / Cap;
  const accWeighted = (1 - weightedErr) * 100;

  // MAE for reference
  const mae = (sumD / n) / Cap;
  const accMAE = (1 - mae) * 100;

  // Compute weights for visualization
  data.forEach(x => {
    x.weight = sumD > 0 ? x.d / sumD : 0;
    x.weightedD2 = x.d2 * x.weight;
    x.normalD2 = x.d2 / n; // standard RMSE contribution per point
    // normalize for chart display
    x.dNorm = x.d / Cap;
    x.d2Norm = x.d2 / (Cap * Cap);
    x.weightedContrib = x.weightedD2 / (Cap * Cap); // contribution to weighted formula
  });

  return { data, rmse, weightedErr, mae, accRMSE, accWeighted, accMAE, Cap, n };
}

const C = {
  bg: "#f5f5f7", card: "#ffffff", border: "#e5e7eb",
  text: "#1a1a2e", muted: "#6b7280",
  actual: "#059669", predicted: "#2563eb",
  devBar: "#d97706", devSqBar: "#dc2626",
  accent: "#7c3aed", grid: "#f0f0f0", red: "#dc2626", green: "#059669",
  weighted: "#9333ea",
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
  return (<div style={{ background: "#f8f9fc", border: `1px solid ${C.border}`, borderRadius: 7, padding: "12px 16px", fontFamily: MONO, fontSize: 12.5, color: C.text, lineHeight: 1.9, overflowX: "auto", margin: "10px 0" }}>{children}</div>);
}
function Tag({ color, children }) {
  return (<span style={{ display: "inline-block", background: color + "14", color, border: `1px solid ${color}30`, borderRadius: 4, padding: "0 5px", fontSize: 11, fontFamily: MONO, fontWeight: 600, margin: "0 1px" }}>{children}</span>);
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
  return (<div style={{ marginTop: 12, padding: "10px 14px", background: bg, border: `1px solid ${border}`, borderRadius: 7, fontSize: 12, color, lineHeight: 1.75, fontFamily: SANS }}>{children}</div>);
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

// ── Section 1: Weighted RMSE illustration ──
function WeightedRMSESection() {
  const { data, rmse, weightedErr, mae, accRMSE, accWeighted, accMAE, Cap, n } = useMemo(() => generatePowerData(), []);

  return (
    <Section title="① 准确率计算：偏差加权 RMSE（华北特有）" sub={`模拟光伏 · Cap=${Cap}MW · n=${n} · 11:00-12:30 注入突发遮云`}>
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
            <Line type="monotone" dataKey="actual" name="实际 pi" stroke={C.actual} strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="predicted" name="预测 p′i" stroke={C.predicted} strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Three-way comparison: |d|, d² (RMSE), weighted d²×w (North China) */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12, marginTop: 16 }}>
        <div>
          <div style={{ fontSize: 10, color: C.devBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>|di| — 线性偏差</div>
          <div style={{ width: "100%", height: 120 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={false} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7, fontFamily: MONO }} stroke={C.grid} />
                <Bar dataKey="d" name="|di|" barSize={3}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devBar} fillOpacity={d.isOutlier ? 0.85 : 0.5} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 10, color: C.devSqBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>di² — 标准RMSE</div>
          <div style={{ width: "100%", height: 120 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={false} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7, fontFamily: MONO }} stroke={C.grid} />
                <Bar dataKey="d2" name="di²" barSize={3}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devSqBar} fillOpacity={d.isOutlier ? 0.85 : 0.4} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 10, color: C.weighted, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>di²×wi — 华北加权</div>
          <div style={{ width: "100%", height: 120 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={false} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7, fontFamily: MONO }} stroke={C.grid} />
                <Bar dataKey="weightedD2" name="di²×wi" barSize={3}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.weighted} fillOpacity={d.isOutlier ? 0.85 : 0.5} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <Tip bg="#f5f3ff" border="#ddd6fe" color="#5b21b6">
        <strong>华北公式的放大效应比标准RMSE更强。</strong>化简后，误差 = √(Σ|di|³ / Σ|di|) / Cap。
        标准RMSE用二次矩（每点等权），华北用<strong>三次矩除以一次矩</strong>的平方根（偏差越大权重越高）。异常点在右图中占比远高于中图，因此华北口径准确率通常更低而非更高。
      </Tip>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginTop: 14 }}>
        <Stat label="MAE (一次)" value={`${(mae*100).toFixed(2)}%`} sub="Σ|di|/(n·Cap)" color={C.devBar} />
        <Stat label="标准RMSE (二次)" value={`${(rmse*100).toFixed(2)}%`} sub="√(Σdi²/n)/Cap" color={C.devSqBar} />
        <Stat label="华北加权 (三次)" value={`${(weightedErr*100).toFixed(2)}%`} sub="√(Σ|di|³/Σ|di|)/Cap" color={C.weighted} />
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginTop: 8 }}>
        <Stat label="Acc (若MAE)" value={`${accMAE.toFixed(1)}%`} color={C.green} />
        <Stat label="Acc (若标准RMSE)" value={`${accRMSE.toFixed(1)}%`} color={C.devSqBar} />
        <Stat label="Acc (华北·实际)" value={`${accWeighted.toFixed(1)}%`} color={C.weighted} />
      </div>

      <Formula>
        <div style={{ color: C.text }}>
          Acc = 1 − <span style={{color:C.weighted}}>√</span>( Σ[(<Tag color={C.actual}>pi</Tag> − <Tag color={C.predicted}>p′i</Tag>)² ·
          <span style={{color:C.weighted}}> wi</span>] ) / <Tag color={C.text}>Cap</Tag>
        </div>
        <div style={{ marginTop: 4, fontSize: 11, color: C.muted }}>
          {"其中 "}<span style={{color:C.weighted}}>wi</span>{" = |pi−p′i| / Σ|pj−p′j|　化简后 = √( Σ|di|³ / Σ|di| ) / Cap"}
        </div>
        <div style={{ marginTop: 4, fontSize: 10.5, color: C.muted }}>
          <Tag color={C.actual}>pi</Tag> 实际功率　<Tag color={C.predicted}>{"p′i"}</Tag> 预测功率　<Tag color={C.text}>Cap</Tag> 最大开机容量　n=考核点数
        </div>
      </Formula>
    </Section>
  );
}

// ── Section 2: Comparison table ──
function CompTable() {
  const rows = [
    ["预测时域", "次日0时~240h", "次日0时~240h", "15min~4h"],
    ["上报频率", "每日8时/20时", "同左", "每15min"],
    ["Acc公式中Cap", "当日最大开机容量", "当日最大开机容量", "预测期内最大开机容量"],
    ["λ汇总", "单日直接算Acc", "10天Acc取平均 ⬅", "各时刻Acc′取平均"],
    ["及格线", "85%", "75%", "90%"],
    ["考核系数", "0.4 h", "0.5 h", "0.4 h"],
    ["漏报罚则", "装机容量×0.1h/次", "同左", "上报率每降1%：×0.1h"],
  ];
  const hlRows = [3];

  return (
    <Section title="② 三种考核的参数差异" sub="华北将中期和短期合并为【中短期】，拆分为日前和10天平均两个子考核">
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr>
              {["", "中短期·日前", "中短期·10天平均", "超短期"].map((h, j) => (
                <th key={j} style={{ padding: "8px 10px", fontSize: 10.5, fontWeight: 700, fontFamily: MONO, textAlign: j === 0 ? "left" : "center", borderBottom: `2px solid ${C.border}`, color: [C.muted, C.predicted, C.accent, C.actual][j] }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} style={{ background: i % 2 ? "#f9fafb" : "transparent" }}>
                {r.map((c, j) => (
                  <td key={j} style={{
                    padding: "7px 10px", fontSize: 11, fontFamily: MONO,
                    color: j === 0 ? C.muted : (hlRows.includes(i) && j > 0) ? C.weighted : C.text,
                    fontWeight: (j === 0 || hlRows.includes(i)) ? 600 : 400,
                    textAlign: j === 0 ? "left" : "center",
                    borderBottom: `1px solid ${C.border}`,
                  }}>{c}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Tip bg="#fffbeb" border="#fde68a" color="#92400e">
        <strong>与华东的关键区别：</strong>①公式不是标准RMSE而是偏差加权RMSE（三次矩）；②归一化基准是Cap（开机容量）而非装机容量；③中短期合并为一类，拆分日前和10天两个子考核；④罚款用"考核电量×电价"而非直接公式。
      </Tip>
    </Section>
  );
}

// ── Section 3: Penalty calculator ──
function PenaltyCalc() {
  const [pt, setPt] = useState("day_ahead");
  const [acc, setAcc] = useState(80);
  const [pn, setPn] = useState(100); // 装机容量
  const [price, setPrice] = useState(400);

  const cfgs = {
    day_ahead: { tgt: 85, coeff: 0.4, lbl: "日前准确率", c: C.predicted },
    ten_day: { tgt: 75, coeff: 0.5, lbl: "10天平均准确率", c: C.accent },
    ultra_short: { tgt: 90, coeff: 0.4, lbl: "超短期准确率", c: C.actual },
  };

  const cfg = cfgs[pt];
  const gap = Math.max(0, cfg.tgt - acc);
  const assessEnergy = (gap / 100) * pn * cfg.coeff; // MWh
  const daily = assessEnergy * price;

  const curve = [];
  for (let a = Math.max(0, cfg.tgt - 30); a <= cfg.tgt + 2; a += 0.5) {
    const g = Math.max(0, cfg.tgt - a);
    curve.push({ accuracy: a, energy: Math.round((g / 100) * pn * cfg.coeff * 1000) / 1000, penalty: Math.round((g / 100) * pn * cfg.coeff * price * 100) / 100 });
  }

  return (
    <Section title="③ 考核电量 & 罚款计算器" sub="切换考核类型，拖动参数查看考核电量和对应罚款">
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 16 }}>
        {Object.entries(cfgs).map(([k, v]) => (
          <button key={k} onClick={() => { setPt(k); if (acc >= v.tgt) setAcc(v.tgt - 5); }}
            style={{ padding: "4px 10px", fontSize: 10.5, fontFamily: MONO, fontWeight: pt === k ? 700 : 400, border: `1px solid ${pt === k ? v.c : C.border}`, background: pt === k ? v.c + "10" : "#fff", color: pt === k ? v.c : C.muted, borderRadius: 5, cursor: "pointer" }}>
            {v.lbl}
          </button>
        ))}
      </div>

      {[
        { l: "准确率 Acc", v: acc, s: setAcc, min: Math.max(0, cfg.tgt - 30), max: cfg.tgt, step: 0.1, fmt: v => `${v.toFixed(1)}%`, ac: cfg.c },
        { l: "装机容量 Pn", v: pn, s: setPn, min: 10, max: 500, step: 10, fmt: v => `${v} MW`, ac: C.text },
        { l: "电价", v: price, s: setPrice, min: 200, max: 800, step: 10, fmt: v => `${v} ¥/MWh`, ac: C.text },
      ].map((x, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, width: 90, flexShrink: 0 }}>{x.l}</div>
          <input type="range" min={x.min} max={x.max} step={x.step} value={x.v} onChange={e => x.s(parseFloat(e.target.value))} style={{ flex: 1, accentColor: x.ac }} />
          <div style={{ fontSize: 12, color: C.text, fontFamily: MONO, fontWeight: 700, width: 80, textAlign: "right" }}>{x.fmt(x.v)}</div>
        </div>
      ))}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 10, margin: "16px 0" }}>
        <Stat label="缺口" value={`${gap.toFixed(1)}%`} sub="目标 − 实际" color={gap > 0 ? C.red : C.green} />
        <Stat label="考核电量" value={`${assessEnergy.toFixed(1)}`} sub="MWh" color={C.weighted} />
        <Stat label="每日罚款" value={`¥${daily.toFixed(0)}`} color={daily > 0 ? C.red : C.green} />
        <Stat label="月估算 ×30" value={`¥${(daily*30).toLocaleString("zh-CN",{maximumFractionDigits:0})}`} color={daily > 0 ? C.red : C.green} />
      </div>

      <div style={{ width: "100%", height: 190 }}>
        <ResponsiveContainer>
          <AreaChart data={curve} margin={{ top: 6, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} />
            <XAxis dataKey="accuracy" tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid}
              label={{ value: "准确率 (%)", position: "insideBottom", offset: -2, style: { fill: C.muted, fontSize: 9 } }} />
            <YAxis tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid}
              label={{ value: "元/日", angle: -90, position: "insideLeft", style: { fill: C.muted, fontSize: 9 } }} />
            <Tooltip content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0]?.payload;
              return (
                <div style={{ background: "#fff", border: `1px solid ${C.border}`, borderRadius: 5, padding: "5px 9px", fontSize: 10.5, fontFamily: MONO, boxShadow: "0 1px 4px rgba(0,0,0,0.06)" }}>
                  <div style={{ color: C.muted }}>Acc={p?.accuracy}%</div>
                  <div style={{ color: C.weighted }}>电量: {p?.energy?.toFixed(2)} MWh</div>
                  <div style={{ color: C.red, fontWeight: 700 }}>¥{p?.penalty?.toFixed(0)}/日</div>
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
        <div>考核电量 = (<Tag color={C.green}>目标</Tag> − <Tag color={C.red}>Acc</Tag>) × <Tag color={C.text}>Pn</Tag> × <Tag color={C.accent}>系数</Tag></div>
        <div style={{ marginTop: 5, fontSize: 10.5, color: C.muted }}>
          = ({cfg.tgt}% − {acc.toFixed(1)}%) × {pn}MW × {cfg.coeff}h = <span style={{color:C.weighted, fontWeight:700}}>{assessEnergy.toFixed(2)} MWh</span>
        </div>
        <div style={{ marginTop: 3, fontSize: 10.5, color: C.muted }}>
          罚款 = 考核电量 × 电价 = {assessEnergy.toFixed(2)} × {price} = <span style={{color:C.red, fontWeight:700}}>¥{daily.toFixed(2)}/日</span>
        </div>
      </Formula>

      <Tip bg="#fef2f2" border="#fecaca" color="#991b1b">
        注意：日前和10天平均可同时触发考核，两项考核电量叠加计算。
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
            {["情形", "处罚标准"].map((h, j) => (
              <th key={j} style={{ padding: "7px 10px", fontSize: 10.5, fontWeight: 600, fontFamily: MONO, textAlign: "left", borderBottom: `2px solid ${C.border}`, color: C.muted }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[
            ["中短期漏报·每次", "装机容量 × 0.1 h"],
            ["超短期上报率每降1%", "装机容量 × 0.1 h"],
            ["装机容量变化未24h内报", "装机容量 × 0.1 h / 次"],
            ["可用容量变化未4h内报", "装机容量 × 0.1 h / 次"],
            ["测光数据准确率每降1%", "装机容量 × 0.01 h"],
          ].map((r, i) => (
            <tr key={i} style={{ background: i % 2 ? "#f9fafb" : "transparent" }}>
              {r.map((c, j) => (
                <td key={j} style={{ padding: "7px 10px", fontSize: 11, fontFamily: MONO, color: j === 0 ? C.text : C.muted, borderBottom: `1px solid ${C.border}`, fontWeight: j === 1 ? 600 : 400 }}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ fontSize: 12, fontWeight: 600, color: C.text, fontFamily: SANS, marginBottom: 6 }}>免考核情形</div>
      {[
        ["⚡", "光伏受限时段"],
        ["🔧", "电网检修、AGC调试导致的出力波动"],
        ["🖥️", "技术支持系统主站原因导致无法上报"],
      ].map(([ico, txt], i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 9, padding: "7px 11px", background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 6, fontSize: 11.5, fontFamily: SANS, color: "#166534", marginBottom: 5 }}>
          <span style={{ fontSize: 14 }}>{ico}</span>{txt}
        </div>
      ))}
    </Section>
  );
}

// ── Section 5: East vs North comparison ──
function RegionCompare() {
  const rows = [
    ["误差度量", "标准RMSE（二次）", "偏差加权RMSE（三次）"],
    ["归一化基准", "Pn（当日开机容量）", "Cap（最大开机容量）"],
    ["中短期分类", "中期(0-240h) + 短期(0-72h)", "合并为中短期，拆日前/10天"],
    ["罚款表达", "直接公式出金额", "先算考核电量，再×电价"],
    ["月度封顶", "所有项≤发电量×2%×电价", "文件未明确总封顶"],
    ["超短期及格线", "97%（光伏）", "90%"],
  ];

  return (
    <Section title="⑤ 华东 vs 华北 对比" sub="同一考核目标，完全不同的实现路径">
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr>
              {["", "华东", "华北"].map((h, j) => (
                <th key={j} style={{ padding: "8px 10px", fontSize: 10.5, fontWeight: 700, fontFamily: MONO, textAlign: j === 0 ? "left" : "center", borderBottom: `2px solid ${C.border}`, color: j === 0 ? C.muted : j === 1 ? C.predicted : C.weighted }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} style={{ background: i % 2 ? "#f9fafb" : "transparent" }}>
                {r.map((c, j) => (
                  <td key={j} style={{ padding: "7px 10px", fontSize: 11, fontFamily: MONO, color: j === 0 ? C.muted : C.text, fontWeight: j === 0 ? 600 : 400, textAlign: j === 0 ? "left" : "center", borderBottom: `1px solid ${C.border}` }}>{c}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

export default function App() {
  return (
    <div style={{ background: C.bg, minHeight: "100vh", padding: "24px 16px", fontFamily: SANS }}>
      <div style={{ maxWidth: 740, margin: "0 auto" }}>
        <div style={{ marginBottom: 22 }}>
          <h1 style={{ fontSize: 18, fontWeight: 800, color: C.text, margin: 0, fontFamily: SANS }}>华北电网 · 光伏功率预测考核机制</h1>
          <p style={{ fontSize: 11.5, color: C.muted, margin: "5px 0 0" }}>依据《华北区域光伏电站并网运行管理实施细则》（2022年修订版）· 附录2</p>
        </div>
        <WeightedRMSESection />
        <CompTable />
        <PenaltyCalc />
        <Misc />
        <RegionCompare />
      </div>
    </div>
  );
}

import React, { useState, useMemo } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, Area, AreaChart, ComposedChart, Bar, ResponsiveContainer, Cell, ReferenceArea } from "recharts";

// ── 模拟数据生成 ──
function generatePowerData() {
  const data = [];
  const Cap = 100; // 可用容量 (MW)
  const rng = (s) => { s = Math.sin(s) * 10000; return s - Math.floor(s); };
  let s = 10;

  for (let i = 0; i < 96; i++) {
    const hour = i * 0.25;
    // 用正弦波包络模拟光伏，加入随机噪声
    const sunAngle = Math.max(0, Math.sin((hour - 6) * Math.PI / 12));
    const cloudNoise = (rng(s++) - 0.5) * 10;
    let actual = Math.max(0, sunAngle * 85 + cloudNoise);
    let predError = (rng(s++) - 0.5) * 12 + Math.sin(i * 0.5) * 4;
    let predicted = Math.max(0, sunAngle * 85 + predError * 0.6);

    // 注入异常偏差区间 (如突发强遮云)，实际功率断崖式下跌，预测未能捕捉
    if (i >= 48 && i <= 56) {
      actual = actual * 0.2;
    }

    // 计算偏差 (注意：华中基准为可用容量 Cap)
    const dev = (actual - predicted) / Cap;
    const absDev = Math.abs(dev);
    const devSq = dev * dev;

    const hh = Math.floor(hour);
    const mm = Math.round((hour % 1) * 60);
    data.push({
      index: i,
      hour: `${hh.toString().padStart(2, '0')}:${mm.toString().padStart(2, '0')}`,
      actual: Math.round(actual * 100) / 100,
      predicted: Math.round(predicted * 100) / 100,
      absDev: Math.round(absDev * 10000) / 10000,
      devSq: Math.round(devSq * 100000) / 100000,
      isOutlier: i >= 48 && i <= 56,
    });
  }

  const n = data.length;
  const sumAbsDev = data.reduce((a, d) => a + d.absDev, 0);
  const sumDevSq = data.reduce((a, d) => a + d.devSq, 0);
  const mae = sumAbsDev / n;
  const rmse = Math.sqrt(sumDevSq / n);
  const accMAE = (1 - mae) * 100;
  const accRMSE = (1 - rmse) * 100;

  return { data, mae, rmse, accMAE, accRMSE, Cap, n };
}

// ── 视觉与样式规范 ──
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

// ── 区块①：准确率计算可视化 ──
function RMSESection() {
  const { data, mae, rmse, accMAE, accRMSE, Cap, n } = useMemo(() => generatePowerData(), []);

  return (
    <Section title="① 华中统方公式：RMSE 的平方放大效应" sub={`基于华中区域细则 · Cap=${Cap}MW · 12:00-14:00 注入突发异常偏差`}>
      <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, marginBottom: 4 }}>实际功率 vs 预测功率</div>
      <div style={{ width: "100%", height: 210 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 6, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} />
            <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} interval={7} stroke={C.grid} />
            <YAxis tick={{ fill: C.muted, fontSize: 8.5, fontFamily: MONO }} stroke={C.grid} label={{ value: "MW", angle: -90, position: "insideLeft", style: { fill: C.muted, fontSize: 9 } }} />
            <Tooltip content={<ChartTip />} />
            <Legend wrapperStyle={{ fontSize: 10.5, fontFamily: MONO }} />
            <ReferenceArea x1="12:00" x2="14:00" fill="#fef2f2" fillOpacity={0.9} label={{ value: "突发异常", position: "insideTop", style: { fill: C.red, fontSize: 9, fontFamily: MONO } }} />
            <Line type="monotone" dataKey="actual" name="实际 P_Mi" stroke={C.actual} strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="predicted" name="预测 P_Pi" stroke={C.predicted} strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginTop: 16 }}>
        <div>
          <div style={{ fontSize: 10.5, color: C.devBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>|线性偏差| / Cap</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 6, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} interval={11} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} stroke={C.grid} />
                <Tooltip content={<ChartTip />} />
                <Bar dataKey="absDev" name="|dev|/Cap" barSize={3.5}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devBar} fillOpacity={d.isOutlier ? 0.85 : 0.5} />)}
                </Bar>
                <ReferenceLine y={mae} stroke={C.devBar} strokeDasharray="4 3" strokeWidth={1.5}
                  label={{ value: `MAE=${(mae * 100).toFixed(2)}%`, position: "right", style: { fill: C.devBar, fontSize: 8, fontFamily: MONO, fontWeight: 700 } }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 10.5, color: C.devSqBar, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>(偏差/Cap)² — 华中考核本质</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 4, right: 6, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} />
                <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} interval={11} stroke={C.grid} />
                <YAxis tick={{ fill: C.muted, fontSize: 7.5, fontFamily: MONO }} stroke={C.grid} />
                <Tooltip content={<ChartTip />} />
                <Bar dataKey="devSq" name="(dev/Cap)²" barSize={3.5}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devSqBar} fillOpacity={d.isOutlier ? 0.85 : 0.4} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginTop: 14 }}>
        <Stat label="线性 MAE" value={`${(mae * 100).toFixed(2)}%`} sub="平均绝对误差" color={C.devBar} />
        <Stat label="华中 RMSE" value={`${(rmse * 100).toFixed(2)}%`} sub="均方根误差" color={C.devSqBar} />
        <Stat label="准确率 λ" value={`${accRMSE.toFixed(1)}%`} sub="1 − RMSE" color={C.actual} />
      </div>

      <Formula>
        <div>λ = (1 − <span style={{ color: C.red }}>√</span>Σ(<Tag color={C.actual}>P_Mi</Tag> − <Tag color={C.predicted}>P_Pi</Tag>)<span style={{ color: C.red }}>²</span> / (<Tag color={C.text}>Cap</Tag> × <span style={{ color: C.red }}>√</span><span style={{ color: C.accent }}>n</span>)) × 100%</div>
        <div style={{ marginTop: 6, fontSize: 10.5, color: C.muted }}>
          <Tag color={C.actual}>P_Mi</Tag> i时刻实际功率　<Tag color={C.predicted}>P_Pi</Tag> i时刻预测功率　<Tag color={C.text}>Cap</Tag> 可用容量
        </div>
      </Formula>
    </Section>
  );
}

// ── 区块②：三种预测参数对比表 ──
function CompTable() {
  const rows = [
    ["预测时域", "次日0时至未来240h", "次日0时至24h", "未来15min至4h"],
    ["上报频率", "每日1次 (9:00前)", "每日1次 (9:00前)", "每15分钟滚动上报"],
    ["样本截取", "仅取第10日 (第217-240h)", "次日全天 (0-24h)", "仅取第4小时"],
    ["考核公式", "同上 RMSE (归一化Cap)", "同上 RMSE (归一化Cap)", "同上 RMSE (归一化Cap)"],
    ["及格线·风电", "70%", "83%", "87%"],
    ["及格线·光伏", "75%", "85%", "90%"],
    ["月度封顶(单项)", "上网电量 1% / 2%", "上网电量 1% / 2%", "上网电量 1% / 2%"],
  ];
  const hlRows = [2, 3];

  return (
    <Section title="② 三种预测的参数差异" sub="华中区域特点：三类预测共用一套RMSE公式，但样本考核窗口不同">
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr>
              {["", "中期", "日前", "超短期"].map((h, j) => (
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
                    color: j === 0 ? C.muted : (j === 2 && hlRows.includes(i)) ? C.accent : C.text,
                    fontWeight: (j === 0 || (hlRows.includes(i) && j > 0)) ? 600 : 400,
                    textAlign: j === 0 ? "left" : "center",
                    borderBottom: `1px solid ${C.border}`,
                    background: (j > 0 && hlRows.includes(i)) ? "#fef2f208" : undefined,
                  }}>{c}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Tip bg="#eff6ff" border="#bfdbfe" color="#1e3a8a">
        <strong>核心特点：</strong>华中的超短期并不采用“多次预测取均值”或“误差带”考核，而是严格提取**第4小时**的预测数据，代入统一的平方放大型RMSE公式中计算准确率。
      </Tip>
    </Section>
  );
}

// ── 区块③：罚款计算器 ──
function PenaltyCalc() {
  const [pt, setPt] = useState("solar_day");
  const [acc, setAcc] = useState(80);
  const [cap, setCap] = useState(100);
  const [price, setPrice] = useState(400);

  const cfgs = {
    wind_mid: { tgt: 70, lbl: "风电·中期", c: C.accent },
    wind_day: { tgt: 83, lbl: "风电·日前", c: C.predicted },
    wind_ultra: { tgt: 87, lbl: "风电·超短期", c: C.actual },
    solar_mid: { tgt: 75, lbl: "光伏·中期", c: C.accent },
    solar_day: { tgt: 85, lbl: "光伏·日前", c: C.predicted },
    solar_ultra: { tgt: 90, lbl: "光伏·超短期", c: C.actual },
  };

  const cfg = cfgs[pt];
  const gap = Math.max(0, cfg.tgt - acc);
  // 考核电量 (MWh) = (及格线% - 实际%) * Pn * H7(1小时)
  const penaltyVol = (gap / 100) * cap * 1; 
  // 考核费用 = 考核电量 * 电价 (H8默认为1)
  const penaltyFine = penaltyVol * price;

  const curve = [];
  for (let a = Math.max(0, cfg.tgt - 30); a <= cfg.tgt + 2; a += 0.5) {
    curve.push({ accuracy: a, fine: Math.round((Math.max(0, cfg.tgt - a) / 100) * cap * 1 * price * 100) / 100 });
  }

  return (
    <Section title="③ 罚款计算器" sub="切换场景，滑动参数查看每日考核费用（以 H7=1, H8=1 为基准）">
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 16 }}>
        {Object.entries(cfgs).map(([k, v]) => (
          <button key={k} onClick={() => { setPt(k); if (acc >= v.tgt) setAcc(v.tgt - 4); }}
            style={{ padding: "4px 10px", fontSize: 10.5, fontFamily: MONO, fontWeight: pt === k ? 700 : 400, border: `1px solid ${pt === k ? v.c : C.border}`, background: pt === k ? v.c + "10" : "#fff", color: pt === k ? v.c : C.muted, borderRadius: 5, cursor: "pointer" }}>
            {v.lbl}
          </button>
        ))}
      </div>

      {[
        { l: "准确率 λ", v: acc, s: setAcc, min: 50, max: 100, step: 0.1, fmt: v => `${v.toFixed(1)}%`, ac: cfg.c },
        { l: "额定容量 Pn", v: cap, s: setCap, min: 10, max: 500, step: 10, fmt: v => `${v} MW`, ac: C.text },
        { l: "平均电价", v: price, s: setPrice, min: 200, max: 800, step: 10, fmt: v => `${v} ¥/MWh`, ac: C.text },
      ].map((x, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <div style={{ fontSize: 10.5, color: C.muted, fontFamily: MONO, width: 85, flexShrink: 0 }}>{x.l}</div>
          <input type="range" min={x.min} max={x.max} step={x.step} value={x.v} onChange={e => x.s(parseFloat(e.target.value))} style={{ flex: 1, accentColor: x.ac }} />
          <div style={{ fontSize: 12, color: C.text, fontFamily: MONO, fontWeight: 700, width: 80, textAlign: "right" }}>{x.fmt(x.v)}</div>
        </div>
      ))}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, margin: "16px 0" }}>
        <Stat label="准确率缺口" value={`${gap.toFixed(1)}%`} sub="及格线 − λ实际" color={gap > 0 ? C.red : C.green} />
        <Stat label="日考核电量" value={`${penaltyVol.toFixed(1)} MWh`} color={penaltyVol > 0 ? C.devBar : C.green} />
        <Stat label="日估算费用" value={`¥${penaltyFine.toLocaleString("zh-CN", { maximumFractionDigits: 0 })}`} color={penaltyFine > 0 ? C.red : C.green} />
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
            <Area type="monotone" dataKey="fine" stroke={C.red} fill={C.red} fillOpacity={0.08} strokeWidth={2} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <Formula>
        <div>F = (<Tag color={C.green}>及格线</Tag> − <Tag color={C.red}>λ实际</Tag>) × <Tag color={C.text}>Pn</Tag> × <Tag color={C.accent}>H7</Tag> × <Tag color={C.predicted}>电价</Tag></div>
        <div style={{ marginTop: 5, fontSize: 10.5, color: C.muted }}>
          = ({cfg.tgt}% − {acc.toFixed(1)}%) × {cap}MW × 1h × {price}¥/MWh = <span style={{ color: C.red, fontWeight: 700 }}>¥{penaltyFine.toFixed(0)}/日</span>
        </div>
      </Formula>
    </Section>
  );
}

// ── 区块④：漏报考核 + 免考核情形 ──
function Misc() {
  return (
    <Section title="④ 漏报考核 & 免考核">
      <table style={{ width: "100%", borderCollapse: "collapse", marginBottom: 14 }}>
        <thead>
          <tr>
            {["违规情形", "单次考核力度", "月度累加封顶"].map((h, j) => (
              <th key={j} style={{ padding: "7px 10px", fontSize: 10.5, fontWeight: 600, fontFamily: MONO, textAlign: "left", borderBottom: `2px solid ${C.border}`, color: C.muted }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[
            ["中期/日前/超短期漏报错报", "全场站当月上网电量的 0.1%", "当月上网电量的 2%"],
            ["功率预测历史数据漏报", "全场站当月上网电量的 0.5%", "无明确单项封顶"],
            ["气象站/测风塔数据合格率越限", "每降1%，考核当月电量的 0.1%", "当月上网电量的 2%"],
          ].map((r, i) => (
            <tr key={i} style={{ background: i % 2 ? "#f9fafb" : "transparent" }}>
              {r.map((c, j) => (
                <td key={j} style={{ padding: "7px 10px", fontSize: 11, fontFamily: MONO, color: j === 0 ? C.text : C.red, borderBottom: `1px solid ${C.border}`, fontWeight: j > 0 ? 600 : 400 }}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ fontSize: 12, fontWeight: 600, color: C.text, fontFamily: SANS, marginBottom: 6 }}>免考核情形</div>
      {[
        ["⚡", "发电受限时段（电网限电）"],
        ["🔧", "经电力调度机构批准同意的功率预测相关系统检修期间"]
      ].map(([ico, txt], i) => (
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
          <h1 style={{ fontSize: 18, fontWeight: 800, color: C.text, margin: 0, fontFamily: SANS }}>华中区域 · 功率预测考核机制</h1>
          <p style={{ fontSize: 11.5, color: C.muted, margin: "5px 0 0" }}>依据《华中区域电力并网运行管理实施细则》(豫鄂湘赣川渝)</p>
        </div>
        <RMSESection />
        <CompTable />
        <PenaltyCalc />
        <Misc />
      </div>
    </div>
  );
}
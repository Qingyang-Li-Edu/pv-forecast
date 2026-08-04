import React, { useState, useMemo } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend,
  ReferenceLine, Area, AreaChart, ComposedChart, Bar, ResponsiveContainer, Cell, ReferenceArea
} from "recharts";

// 生成模拟功率数据：注入异常区间
function generatePowerData() {
  const data = [];
  const PN = 100; // 开机容量 100MW
  const rng = (s) => { s = Math.sin(s) * 10000; return s - Math.floor(s); };
  let s = 42;

  for (let i = 0; i < 96; i++) {
    const hour = i * 0.25;
    // 光伏日出日落包络
    const sunAngle = Math.max(0, Math.sin((hour - 6) * Math.PI / 12));
    const cloudNoise = (rng(s++) - 0.5) * 12;
    
    let actual = Math.max(0, sunAngle * 82 + cloudNoise);
    let predError = (rng(s++) - 0.5) * 14 + Math.sin(i * 0.3) * 3;
    let predicted = Math.max(0, sunAngle * 82 + predError * 0.5);

    // 异常注入：突发强遮云 (11:00-12:30, i=44..50)
    const isOutlier = i >= 44 && i <= 50;
    if (isOutlier) {
      actual = actual * 0.15; // 实际出力骤降
    }

    const dev = actual - predicted;
    const absDev = Math.abs(dev);
    const devSq = (dev / PN) * (dev / PN) * 100; // 放大比例用于可视化
    
    // 西北短期积分电量算法模拟（光伏：容忍20%偏差）
    let integralDev = 0;
    if (predicted > 1.2 * actual) {
      integralDev = 0.25 * (predicted - 1.2 * actual);
    } else if (predicted < 0.8 * actual) {
      integralDev = 0.25 * (0.8 * actual - predicted);
    }

    const hh = Math.floor(hour);
    const mm = Math.round((hour % 1) * 60);
    data.push({
      index: i,
      hour: `${hh.toString().padStart(2, '0')}:${mm.toString().padStart(2, '0')}`,
      hourNum: hour,
      actual: Math.round(actual * 100) / 100,
      predicted: Math.round(predicted * 100) / 100,
      absDev: Math.round(absDev * 100) / 100,
      devSq: Math.round(devSq * 1000) / 1000,
      integralDev: Math.round(integralDev * 100) / 100,
      isOutlier,
    });
  }

  const n = data.length;
  const sumAbs = data.reduce((a, d) => a + d.absDev, 0) / n;
  const sumIntegral = data.reduce((a, d) => a + d.integralDev, 0);
  
  return { data, sumAbs, sumIntegral, PN };
}

// 视觉规范配置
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

// 核心 UI 组件
function Section({ title, sub, children }) {
  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "22px 26px", marginBottom: 22 }}>
      <h2 style={{ fontSize: 16, fontWeight: 700, color: C.text, margin: 0, fontFamily: SANS }}>{title}</h2>
      {sub && <p style={{ fontSize: 12, color: C.muted, margin: "6px 0 0", lineHeight: 1.5, fontFamily: SANS }}>{sub}</p>}
      <div style={{ marginTop: 18 }}>{children}</div>
    </div>
  );
}

function Formula({ children }) {
  return (
    <div style={{ background: "#f8f9fc", border: `1px solid ${C.border}`, borderRadius: 8, padding: "14px 18px", fontFamily: MONO, fontSize: 12.5, color: C.text, lineHeight: 1.9, overflowX: "auto", margin: "14px 0" }}>
      {children}
    </div>
  );
}

function Tag({ color, children }) {
  return (
    <span style={{ display: "inline-block", background: color + "14", color, border: `1px solid ${color}30`, borderRadius: 4, padding: "0 6px", fontSize: 11, fontFamily: MONO, fontWeight: 600, margin: "0 2px" }}>{children}</span>
  );
}

function Stat({ label, value, sub, color }) {
  return (
    <div style={{ background: "#f8f9fc", borderRadius: 8, padding: "12px 16px", textAlign: "center", border: `1px solid ${C.border}`, flex: 1 }}>
      <div style={{ fontSize: 11, color: C.muted, marginBottom: 6, fontFamily: MONO }}>{label}</div>
      <div style={{ fontSize: 20, fontWeight: 700, color, fontFamily: MONO }}>{value}</div>
      {sub && <div style={{ fontSize: 10, color: C.muted, marginTop: 4, fontFamily: SANS }}>{sub}</div>}
    </div>
  );
}

function Tip({ bg, border, color, children }) {
  return (
    <div style={{ marginTop: 14, padding: "12px 16px", background: bg, border: `1px solid ${border}`, borderRadius: 8, fontSize: 12.5, color, lineHeight: 1.6, fontFamily: SANS }}>
      {children}
    </div>
  );
}

function ChartTip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 6, padding: "8px 12px", fontSize: 11, fontFamily: MONO, boxShadow: "0 4px 12px rgba(0,0,0,0.08)" }}>
      <div style={{ color: C.muted, marginBottom: 4 }}>{label}</div>
      {payload.map((p, i) => (
        <div key={i} style={{ color: p.color || p.stroke, marginBottom: 2 }}>
          {p.name}: <strong style={{fontSize: 12}}>{typeof p.value === 'number' ? p.value.toFixed(2) : p.value}</strong>
        </div>
      ))}
    </div>
  );
}

// 区块 1：准确率计算可视化
function RMSESection() {
  const { data, sumIntegral, PN } = useMemo(() => generatePowerData(), []);

  return (
    <Section
      title="① 准确率计算可视化：线性偏差 vs 平方放大"
      sub={`模拟光伏电站 · Pn=${PN}MW · 11:00-12:30 注入突发遮云异常。西北规则采用线性度量（积分电量或调和平均），避免了传统RMSE的平方放大效应。`}
    >
      <div style={{ fontSize: 11, color: C.muted, fontFamily: MONO, marginBottom: 6 }}>实际功率 vs 预测功率 (MW)</div>
      <div style={{ width: "100%", height: 210 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 9, fontFamily: MONO }} interval={11} stroke={C.border} />
            <YAxis tick={{ fill: C.muted, fontSize: 9, fontFamily: MONO }} stroke={C.border} />
            <RechartsTooltip content={<ChartTip />} />
            <Legend wrapperStyle={{ fontSize: 11, fontFamily: MONO, paddingTop: 10 }} />
            <ReferenceArea x1="11:00" x2="12:45" fill={C.red} fillOpacity={0.06} label={{ value: "突发异常区", position: "insideTop", fill: C.red, fontSize: 10, fontFamily: SANS }} />
            <Line type="monotone" dataKey="actual" name="实际功率 Pr" stroke={C.actual} strokeWidth={2.5} dot={false} />
            <Line type="monotone" dataKey="predicted" name="预测功率 Pn" stroke={C.predicted} strokeWidth={2} strokeDasharray="4 4" dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginTop: 24 }}>
        <div>
          <div style={{ fontSize: 11, color: C.devBar, fontFamily: MONO, fontWeight: 600, marginBottom: 6 }}>西北实际度量：绝对偏差量 |Pn - Pr| (线性)</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 5, right: 0, left: -20, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} vertical={false} />
                <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 8, fontFamily: MONO }} interval={15} stroke={C.border} />
                <YAxis tick={{ fill: C.muted, fontSize: 8, fontFamily: MONO }} stroke={C.border} />
                <RechartsTooltip content={<ChartTip />} />
                <Bar dataKey="absDev" name="|偏差|" barSize={3}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devBar} fillOpacity={d.isOutlier ? 0.9 : 0.6} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 11, color: C.devSqBar, fontFamily: MONO, fontWeight: 600, marginBottom: 6 }}>对比RMSE的内核：(偏差/Pn)² (平方放大)</div>
          <div style={{ width: "100%", height: 140 }}>
            <ResponsiveContainer>
              <ComposedChart data={data} margin={{ top: 5, right: 0, left: -20, bottom: 0 }}>
                <CartesianGrid stroke={C.grid} vertical={false} />
                <XAxis dataKey="hour" tick={{ fill: C.muted, fontSize: 8, fontFamily: MONO }} interval={15} stroke={C.border} />
                <YAxis tick={{ fill: C.muted, fontSize: 8, fontFamily: MONO }} stroke={C.border} />
                <RechartsTooltip content={<ChartTip />} />
                <Bar dataKey="devSq" name="(偏差/Pn)²" barSize={3}>
                  {data.map((d, i) => <Cell key={i} fill={d.isOutlier ? C.red : C.devSqBar} fillOpacity={d.isOutlier ? 0.9 : 0.3} />)}
                </Bar>
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <Tip bg="#fef2f2" border="#fecaca" color="#991b1b">
        <strong>核心机理：</strong>西北规则短期预测采用<strong>偏差积分电量（线性）</strong>，超短期采用<strong>调和平均数（收敛性）</strong>。不同于RMSE（右图异常区被剧烈放大），西北度量方式（左图）对极端天气引起的单点巨大偏差更具容忍度，不会因为几十分钟的突发异常导致全天成绩归零。
      </Tip>

      <Formula>
        <div style={{ color: C.accent, fontWeight: 600, marginBottom: 4 }}>短期积分电量公式（以光伏正向越限为例）：</div>
        <div>Dj = 0.25 × ( <Tag color={C.predicted}>Pn</Tag> - 1.2 × <Tag color={C.actual}>Pr</Tag> )  <span style={{ color: C.muted, marginLeft: 10 }}>当 Pn &gt; 1.2Pr 时触发</span></div>
        <div style={{ marginTop: 8, color: C.accent, fontWeight: 600, marginBottom: 4 }}>超短期调和平均数公式（单点）：</div>
        <div>E = 1 - 2 × Σ ( | <Tag color={C.actual}>Pr</Tag> / (<Tag color={C.actual}>Pr</Tag> + <Tag color={C.predicted}>Pn</Tag>) - 0.5 | × 权重系数 )</div>
      </Formula>
    </Section>
  );
}

// 区块 2：对比表
function CompTable() {
  const rows = [
    ["预测时域", "未明确规定", "次日0时至未来72h", "未来第1、2、3、4小时"],
    ["报送频率", "每日按时报送", "每日按时报送", "每日按时报送"],
    ["误差度量", "未明确规定", "绝对偏差积分电量 ⬅", "调和平均数准确率 ⬅"],
    ["汇总逻辑", "未明确规定", "D-1(0.6)/D-2(0.3)/D-3(0.1)加权", "第1~4小时得分直接求和"],
    ["及格线·风电", "未明确规定", "允许 25% 偏差死区", "第1~4h: 80/75/70/65%"],
    ["及格线·光伏", "未明确规定", "允许 20% 偏差死区", "第1~4h: 85/80/75/70%"],
    ["罚款系数(高发期)", "未明确规定", "0.15 分/万千瓦时", "0.0015 分/万千瓦/1%"],
  ];
  const hlRows = [2, 3];

  return (
    <Section title="② 三种预测机制对比" sub="参数提炼自《西北区域电力并网运行管理实施细则》，中期规则文件留白较多。">
      <div style={{ overflowX: "auto", borderRadius: 8, border: `1px solid ${C.border}` }}>
        <table style={{ width: "100%", borderCollapse: "collapse", minWidth: 600 }}>
          <thead>
            <tr style={{ background: "#f9fafb" }}>
              {["考核维度", "中期预测", "短期预测", "超短期预测"].map((h, j) => (
                <th key={j} style={{ padding: "12px 14px", fontSize: 12, fontWeight: 700, fontFamily: SANS, textAlign: j === 0 ? "left" : "center", borderBottom: `2px solid ${C.border}`, color: [C.muted, C.accent, C.predicted, C.actual][j] }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} style={{ background: i % 2 === 0 ? "#ffffff" : "#fcfcfd" }}>
                {r.map((c, j) => {
                  const isHl = j >= 2 && hlRows.includes(i);
                  return (
                    <td key={j} style={{
                      padding: "10px 14px", fontSize: 11.5, fontFamily: j === 0 ? SANS : MONO,
                      color: j === 0 ? C.text : (isHl ? C.red : C.muted),
                      fontWeight: j === 0 || isHl ? 600 : 400,
                      textAlign: j === 0 ? "left" : "center",
                      borderBottom: `1px solid ${C.border}`,
                      background: isHl ? "#fef2f230" : "transparent",
                    }}>{c}</td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Tip bg="#eff6ff" border="#bfdbfe" color="#1e3a8a">
        <strong>核心区别点：</strong>西北的短期考核以<strong>绝对电量积分</strong>为基础（容忍固定百分比死区）；而超短期考核采用<strong>准确率比例</strong>（调和平均算法）。并且短期具有多日加权（D-1占主导），超短期则是多小时累加。
      </Tip>
    </Section>
  );
}

// 区块 3：罚款计算器
function PenaltyCalc() {
  const [pt, setPt] = useState("solar_ultra");
  const [acc, setAcc] = useState(82); // 准确率/免考外偏差率
  const [cap, setCap] = useState(100);
  const [price, setPrice] = useState(1000); // 西北默认 1分 = 1000元

  // 映射配置文件（短期的准确率在这里抽象为得分完成度以便于统一UI交互）
  const cfgs = {
    wind_mid: { tgt: 100, coef: 0, lbl: "风电·中期", c: C.accent, tip: "文件未明确具体公式" },
    solar_mid: { tgt: 100, coef: 0, lbl: "光伏·中期", c: C.accent, tip: "文件未明确具体公式" },
    wind_short: { tgt: 100, coef: 0.15, lbl: "风电·短期", c: C.predicted, tip: "短期目标为0偏差积分。此处百分比演示越限电量折算。" },
    solar_short: { tgt: 100, coef: 0.15, lbl: "光伏·短期", c: C.predicted, tip: "短期目标为0偏差积分。此处百分比演示越限电量折算。" },
    wind_ultra: { tgt: 80, coef: 0.0015, lbl: "风电·超短期", c: C.actual, tip: "超短期第一小时及格线: 80%" },
    solar_ultra: { tgt: 85, coef: 0.0015, lbl: "光伏·超短期", c: C.actual, tip: "超短期第一小时及格线: 85%" },
  };

  const cfg = cfgs[pt];
  const gap = Math.max(0, cfg.tgt - acc);
  
  // 模拟罚款计算
  // 超短期真实公式: (Target - Actual) * Capacity(万千瓦) * 0.0015(分) * 1000(元)
  // 短期真实公式: 积分电量(万千瓦时) * 0.15(分) * 1000(元) -> 这里用gap辅助演示
  let daily = 0;
  if (pt.includes("ultra")) {
    daily = gap * (cap / 10) * cfg.coef * price; 
  } else if (pt.includes("short")) {
    // 假设 gap 代表当日越限积分电量(MWh)， 1MWh = 0.1万千瓦时
    daily = (gap * 0.1) * cfg.coef * price;
  }
  const monthly = daily * 30;

  const curve = [];
  const minAxis = Math.max(0, cfg.tgt - 20);
  for (let a = minAxis; a <= cfg.tgt + 2; a += 0.5) {
    let p = 0;
    const g = Math.max(0, cfg.tgt - a);
    if (pt.includes("ultra")) p = g * (cap / 10) * cfg.coef * price;
    else if (pt.includes("short")) p = (g * 0.1) * cfg.coef * price;
    curve.push({ accuracy: a, penalty: Math.round(p) });
  }

  return (
    <Section title="③ 罚款估算模拟器" sub="受限于西北短期计算高度依赖实时曲线，此处提供超短期罚款公式的标准代入及短期折算模拟。">
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 18 }}>
        {Object.entries(cfgs).map(([k, v]) => (
          <button key={k} onClick={() => { setPt(k); if (acc >= v.tgt) setAcc(Math.max(0, v.tgt - 5)); }}
            style={{ padding: "6px 12px", fontSize: 11.5, fontFamily: SANS, fontWeight: pt === k ? 600 : 400, border: `1px solid ${pt === k ? v.c : C.border}`, background: pt === k ? v.c + "15" : "#fff", color: pt === k ? v.c : C.muted, borderRadius: 6, cursor: "pointer", transition: "all 0.2s" }}>
            {v.lbl}
          </button>
        ))}
      </div>

      <div style={{ marginBottom: 16 }}>
        <span style={{ fontSize: 11, color: C.actual, background: C.actual+"15", padding: "4px 8px", borderRadius: 4 }}>{cfg.tip}</span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 12, marginBottom: 18 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ fontSize: 11.5, color: C.muted, fontFamily: SANS, width: 90, flexShrink: 0 }}>完成度 / 准确率</div>
          <input type="range" min={minAxis} max={cfg.tgt} step={0.5} value={acc} onChange={e => setAcc(parseFloat(e.target.value))} style={{ flex: 1, accentColor: cfg.c }} />
          <div style={{ fontSize: 13, color: C.text, fontFamily: MONO, fontWeight: 700, width: 60, textAlign: "right" }}>{acc}%</div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ fontSize: 11.5, color: C.muted, fontFamily: SANS, width: 90, flexShrink: 0 }}>开机容量 (MW)</div>
          <input type="range" min={10} max={500} step={10} value={cap} onChange={e => setCap(parseFloat(e.target.value))} style={{ flex: 1, accentColor: C.text }} />
          <div style={{ fontSize: 13, color: C.text, fontFamily: MONO, fontWeight: 700, width: 60, textAlign: "right" }}>{cap}</div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ fontSize: 11.5, color: C.muted, fontFamily: SANS, width: 90, flexShrink: 0 }}>每分考核单价</div>
          <input type="range" min={500} max={2000} step={100} value={price} onChange={e => setPrice(parseFloat(e.target.value))} style={{ flex: 1, accentColor: C.text }} />
          <div style={{ fontSize: 13, color: C.text, fontFamily: MONO, fontWeight: 700, width: 60, textAlign: "right" }}>¥{price}</div>
        </div>
      </div>

      <div style={{ display: "flex", gap: 12, margin: "20px 0" }}>
        <Stat label="指标缺口" value={pt.includes("mid") ? "-" : gap.toFixed(1)} sub={pt.includes("short") ? "积分电量模拟量" : "百分点"} color={gap > 0 && !pt.includes("mid") ? C.red : C.green} />
        <Stat label="单日估算罚款" value={`¥${daily.toFixed(0)}`} color={daily > 0 ? C.red : C.green} />
        <Stat label="月度累加估算" value={`¥${monthly.toLocaleString("zh-CN",{maximumFractionDigits:0})}`} color={monthly > 0 ? C.red : C.green} />
      </div>

      <div style={{ width: "100%", height: 190 }}>
        <ResponsiveContainer>
          <AreaChart data={curve} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="accuracy" tick={{ fill: C.muted, fontSize: 9, fontFamily: MONO }} stroke={C.border} />
            <YAxis tick={{ fill: C.muted, fontSize: 9, fontFamily: MONO }} stroke={C.border} />
            <RechartsTooltip content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              return (
                <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 6, padding: "8px 12px", fontSize: 11, fontFamily: MONO, boxShadow: "0 4px 12px rgba(0,0,0,0.08)" }}>
                  <div style={{ color: C.muted }}>变量 = {payload[0]?.payload?.accuracy}</div>
                  <div style={{ color: C.red, fontWeight: 700, fontSize: 13 }}>¥{payload[0]?.value?.toFixed(0)}</div>
                </div>
              );
            }} />
            <ReferenceLine x={acc} stroke={cfg.c} strokeDasharray="3 3" strokeWidth={2} />
            <ReferenceLine x={cfg.tgt} stroke={C.green} strokeDasharray="3 3" strokeWidth={1} label={{ value: "及格线", position: "top", fill: C.green, fontSize: 10 }} />
            <Area type="monotone" dataKey="penalty" stroke={C.red} fill={C.red} fillOpacity={0.1} strokeWidth={2.5} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {pt.includes("ultra") && (
        <Formula>
          <div>F = ( <Tag color={C.green}>目标及格率</Tag> - <Tag color={C.red}>实际准确率</Tag> ) × ( <Tag color={C.text}>Pn</Tag> / 10 ) × <Tag color={C.accent}>0.0015分</Tag> × <Tag color={C.predicted}>C</Tag></div>
          <div style={{ marginTop: 8, fontSize: 11, color: C.muted }}>
            代入: ({cfg.tgt}% - {acc.toFixed(1)}%) × ({cap}MW / 10万千瓦) × {cfg.coef} × ¥{price}/分 = <span style={{ color: C.red, fontWeight: 700 }}>¥{daily.toFixed(0)}</span>
          </div>
        </Formula>
      )}
    </Section>
  );
}

// 区块 4：漏报 + 免考核
function Misc() {
  return (
    <Section title="④ 漏报与系统罚则 & 免考核机制" sub="月度封顶：各项指标月度考核总分不超过 100分/万千瓦；整体要求上限 500分。">
      <table style={{ width: "100%", borderCollapse: "collapse", marginBottom: 20 }}>
        <thead>
          <tr style={{ background: "#fef2f2" }}>
            {["违规情形", "扣分标准", "对应预估罚款(万千瓦)"].map((h,j) => (
              <th key={j} style={{ padding: "10px 14px", fontSize: 11.5, fontWeight: 600, fontFamily: SANS, textAlign: "left", borderBottom: `2px solid #fecaca`, color: C.red }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[
            ["有效数据上传率 < 95%", "每低1%扣 2分/万千瓦", "2,000元 / 1%落后"], 
            ["系统升级改造逾期未完成", "50分 / 月", "50,000元 (固定)"], 
            ["功能完全不具备/未接入", "500分 / 月", "500,000元 (固定上限)"]
          ].map((r,i) => (
            <tr key={i} style={{ borderBottom: `1px solid ${C.border}` }}>
              {r.map((c,j) => (
                <td key={j} style={{ padding: "10px 14px", fontSize: 11.5, fontFamily: j === 0 ? SANS : MONO, color: j === 0 ? C.text : C.muted, fontWeight: j === 1 ? 600 : 400 }}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      
      <div style={{ fontSize: 13, fontWeight: 700, color: C.text, fontFamily: SANS, marginBottom: 10 }}>绿色免考通道 (免考核情形)</div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
        {[
          ["⚡", "限电时段", "场站处于出力受限时段的对应预测数据"],
          ["📉", "超低出力死区", "实际与预测功率均 < 装机容量的 3%"],
          ["🔧", "系统升级报备", "每月24小时 或 3个月内单次72小时"],
          ["🚀", "试运行保护期", "场站带电启动试运后的前30天内"]
        ].map(([ico, title, txt], i) => (
          <div key={i} style={{ padding: "12px 14px", background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
              <span style={{ fontSize: 16 }}>{ico}</span>
              <span style={{ fontSize: 12, fontWeight: 700, color: "#166534", fontFamily: SANS }}>{title}</span>
            </div>
            <div style={{ fontSize: 11, color: "#15803d", fontFamily: SANS, paddingLeft: 24, lineHeight: 1.4 }}>{txt}</div>
          </div>
        ))}
      </div>
    </Section>
  );
}

export default function App() {
  return (
    <div style={{ background: C.bg, minHeight: "100vh", padding: "30px 20px", fontFamily: SANS }}>
      <div style={{ maxWidth: 720, margin: "0 auto" }}>
        <div style={{ marginBottom: 26 }}>
          <h1 style={{ fontSize: 22, fontWeight: 800, color: C.text, margin: 0, fontFamily: SANS, letterSpacing: "-0.5px" }}>西北区域 · 功率预测考核可视化</h1>
          <p style={{ fontSize: 13, color: C.muted, margin: "6px 0 0" }}>基于《西北区域电力并网运行管理实施细则》(西北监能市场〔2023〕95号) 参数映射解析</p>
        </div>
        <RMSESection />
        <CompTable />
        <PenaltyCalc />
        <Misc />
      </div>
    </div>
  );
}
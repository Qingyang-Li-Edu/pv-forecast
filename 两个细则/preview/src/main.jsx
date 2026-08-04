import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import "./index.css";
import NorthChinaGrid from "./pages/NorthChinaGrid.jsx";
import NortheastChinaGrid from "./pages/NortheastChinaGrid.jsx";
import EastChinaGrid from "./pages/EastChinaGrid.jsx";
import CentralChinaGrid from "./pages/CentralChinaGrid.jsx";
import SouthChinaGrid from "./pages/SouthChinaGrid.jsx";
import NorthwestChinaGrid from "./pages/NorthwestChinaGrid.jsx";

function debugLog(hypothesisId, location, message, data) {
  fetch("http://127.0.0.1:7941/ingest/acb578f5-438c-411b-ad50-6b3099d784f3", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Debug-Session-Id": "f57b20",
    },
    body: JSON.stringify({
      sessionId: "f57b20",
      runId: "initial",
      hypothesisId,
      location,
      message,
      data,
      timestamp: Date.now(),
    }),
  }).catch(() => {});
}

const pageRoutes = [
  {
    path: "/north-china",
    label: "华北",
    Component: NorthChinaGrid,
    tone: "violet",
    rule: "偏差加权 RMSE",
    focus: "大偏差权重更高，适合观察突发遮云对准确率的放大影响。",
    meta: ["2022 修订", "短期/超短期", "加权准确率"],
  },
  {
    path: "/northeast-china",
    label: "东北",
    Component: NortheastChinaGrid,
    tone: "cyan",
    rule: "月度平均与电量偏差",
    focus: "覆盖多日准确率、漏报与电量偏差考核，适合看月度约束。",
    meta: ["月度汇总", "漏报考核", "费用封顶"],
  },
  {
    path: "/east-china",
    label: "华东",
    Component: EastChinaGrid,
    tone: "blue",
    rule: "RMSE 平方放大",
    focus: "用同一组曲线对比 MAE 与 RMSE，突出异常点如何拉低得分。",
    meta: ["96 点", "RMSE", "遮云样例"],
  },
  {
    path: "/central-china",
    label: "华中",
    Component: CentralChinaGrid,
    tone: "amber",
    rule: "分段准确率与考核电量",
    focus: "把目标阈值、容量、电价联动起来，快速看罚款敏感性。",
    meta: ["分段阈值", "容量联动", "电量折算"],
  },
  {
    path: "/south-china",
    label: "南方",
    Component: SouthChinaGrid,
    tone: "green",
    rule: "区域参数对照",
    focus: "偏重参数映射与免考核情形，对比不同预测类型的规则边界。",
    meta: ["参数映射", "免考核", "规则对照"],
  },
  {
    path: "/northwest-china",
    label: "西北",
    Component: NorthwestChinaGrid,
    tone: "rose",
    rule: "越限电量与积分单价",
    focus: "突出正负向越限、电量积分和单价换算的实际考核路径。",
    meta: ["越限触发", "积分电量", "单价换算"],
  },
];

function Home() {
  // #region agent log
  debugLog("H1", "src/main.jsx:37", "Home rendered", {
    routeCount: pageRoutes.length,
  });
  // #endregion
  const featured = pageRoutes[0];

  return (
    <main className="home-shell">
      <section className="home-hero">
        <div className="hero-copy">
          <span className="eyebrow">光伏功率预测考核机制预览</span>
          <h1>六大区域细则，一屏进入核心差异</h1>
          <p>
            把各区域的准确率公式、偏差放大、罚款折算和免考核条件整理成可交互页面，
            便于快速比较规则口径与考核结果。
          </p>
          <div className="hero-actions" aria-label="首页快捷入口">
            <Link className="primary-action" to={featured.path}>
              进入{featured.label}示例
            </Link>
            <a className="secondary-action" href="#region-grid">
              查看全部区域
            </a>
          </div>
        </div>

        <aside className="hero-panel" aria-label="总览指标">
          <div>
            <span className="metric-value">6</span>
            <span className="metric-label">区域规则页</span>
          </div>
          <div>
            <span className="metric-value">3</span>
            <span className="metric-label">主要考核维度</span>
          </div>
          <div>
            <span className="metric-value">96</span>
            <span className="metric-label">日内采样点示例</span>
          </div>
        </aside>
      </section>

      <section className="region-section" id="region-grid" aria-labelledby="region-title">
        <div className="section-heading">
          <div>
            <span className="eyebrow">Region Index</span>
            <h2 id="region-title">选择要预览的区域细则</h2>
          </div>
          <p>每张卡片标出该区域页面的主公式、观察重点和关键标签。</p>
        </div>

        <div className="region-grid">
          {pageRoutes.map((page, index) => (
            <Link className={`region-card tone-${page.tone}`} to={page.path} key={page.path}>
              <div className="card-topline">
                <span className="region-index">{String(index + 1).padStart(2, "0")}</span>
                <span className="region-label">{page.label}</span>
              </div>
              <h3>{page.rule}</h3>
              <p>{page.focus}</p>
              <div className="meta-row">
                {page.meta.map((item) => (
                  <span key={item}>{item}</span>
                ))}
              </div>
            </Link>
          ))}
        </div>
      </section>
    </main>
  );
}

function PageLayout({ label, prevPath, nextPath, children }) {
  // #region agent log
  debugLog("H4", "src/main.jsx:58", "PageLayout rendered", {
    label,
    prevPath,
    nextPath,
  });
  // #endregion
  return (
    <main className="page-shell">
      <nav className="page-nav" aria-label={`${label}页面导航`}>
        <Link className="nav-home" to="/">
          返回首页
        </Link>
        <div className="nav-pager">
          {prevPath ? <Link to={prevPath}>上一页</Link> : <span>上一页</span>}
          <strong>{label}</strong>
          {nextPath ? <Link to={nextPath}>下一页</Link> : <span>下一页</span>}
        </div>
      </nav>
      <div className="page-content">{children}</div>
    </main>
  );
}

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Home />} />
        {pageRoutes.map((page, index) => {
          const PrevComponentPath = index > 0 ? pageRoutes[index - 1].path : null;
          const NextComponentPath = index < pageRoutes.length - 1 ? pageRoutes[index + 1].path : null;
          const CurrentComponent = page.Component;

          return (
            <Route
              key={page.path}
              path={page.path}
              element={
                <PageLayout label={page.label} prevPath={PrevComponentPath} nextPath={NextComponentPath}>
                  <CurrentComponent />
                </PageLayout>
              }
            />
          );
        })}
      </Routes>
    </BrowserRouter>
  </StrictMode>
);

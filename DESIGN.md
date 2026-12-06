# DGX Spark Web Manager Design System

## Direction

- 工作场景是设备管理员在桌面显示器（主视口 `1440×900`）或手机（`390×844`）上高频监控与操作单台 NVIDIA DGX Spark（GB10 / 128 GiB 统一内存），界面遵循「清噪音、调布局、省步骤」原则，优先呈现核心状态与高频动作。（用户确认）
- 视觉方向回归冷静、硬件导向的中性工作台，使用低动效与中高信息密度，不引入装饰性渐变、毛玻璃或营销型大标题。（Agent 推断）

## Brand Assets

- 保留产品名称 `DGX Spark` / `Web Manager` 与等宽 `DS` 徽标，桌面端置于侧栏顶部，移动端置于紧凑顶栏。（用户确认）
- 支持浅色、深色与跟随系统三态切换，默认深色，主题状态持久化在 `frontend/src/stores/theme.ts`。（用户确认）

## Semantic Color Roles

所有颜色在 `frontend/src/styles.css` 中通过 CSS 变量定义，并在 `frontend/src/App.tsx` 的 Ant Design `ConfigProvider` 中同步提供对应实体 Hex Token，同时统一收敛复制图标、变体标签与步骤序号文字色（深色高明度硬件橙底配 `#120b06` 深字，浅色沉稳赤铜橙底配纯白字），避免组件库默认蓝色泄漏或低对比度退化。（Agent 推断）

- **表面分层**：`--color-bg` 用于画布底色，`--color-sidebar` 用于导航侧栏，`--color-surface` 用于主内容面，`--color-surface-subtle` 用于次级微底与标签，`--color-surface-raised` 用于浮层与抽屉。（Agent 推断）
- **文字与分隔**：`--color-ink` 用于主标题与核心数据，`--color-muted` 用于次要说明与表头（深浅模式均保证可读对比度），`--color-border-subtle` 与 `--color-border` 仅用于必要的层级与表格行分隔。（Agent 推断）
- **品牌强调色**：`--color-primary`、`--color-primary-hover`、`--color-primary-soft`、`--color-primary-ink` 采用克制的硬件火花橙色系（深色 `#f97316`、浅色 `#c2410c`，与 `frontend/public/favicon.svg` 品牌橙一致），仅用于主操作按钮、导航选中态与正常进度焦点，不用于整块装饰背景。（用户确认）
- **语义状态色**：`--color-info` 仅用于信息与进行中状态，`--color-success` / `--color-warning` / `--color-error` 及其 `*-soft` 变体仅用于真实状态反馈与危险确认，不作装饰。（用户确认）
- **代码与终端面**：`--color-code-bg` 与 `--color-code-ink` 用于日志、命令预览与审批脚本区块。（Agent 推断）

## Typography

- 正文与界面字体使用 `--font-sans`（`Inter` 与中文系统无衬线字体回退），数据、端口、日志与命令使用 `--font-mono`（`JetBrains Mono` 等宽字体）。（用户确认）
- 紧凑工作台层级：页面标题 `20px / 28px`，区块标题 `15px / 22px`，正文 `14px / 21px`，辅助说明与标签 `12px / 18px`；全站可见文字不低于 `12px`，字距固定为 `0`。（Agent 推断）
- 指标、内存、TPS、时间戳与计数统一使用 `.tabular-num`（`font-variant-numeric: tabular-nums`）便于纵向扫视比较。（Agent 推断）
- 移动端（`<= 767px`）所有文本输入控件统一 `16px`，避免 iOS 聚焦时页面自动缩放。（Agent 推断）

## Shape And Surfaces

- **分组先用空间与底色，最后才用线**：页面区块优先用 `--color-surface` 平铺面与间距区分，不使用多层嵌套边框卡片。（Agent 推断）
- 按钮、输入框与菜单选中态统一 `--radius-md`（`6px`），主内容面与浮层统一 `--radius-lg`（`8px`），状态徽章与元信息微标签统一 `--radius-sm`（`4px`）无边框样式；阴影仅留给 Modal、Drawer、Dropdown 浮层。（Agent 推断）

## Layout

- **桌面端**：`220px` 固定分组侧栏（底部集成连接状态、主题切换与账户退出），移除冗余空顶栏，主内容区最大宽度 `1520px`，页面标题与高频操作压缩为单行紧凑 `PageHeader`。（Agent 推断）
- **移动端**：`52px` 顶部栏配左侧导航抽屉，资源指标与流量带转为双列紧凑栅格，数据表自动切换为分隔列表视图。（用户确认）
- **首屏优先**：概览页首屏同时可见设备状态条、资源指标带、实时流量、运行中推理服务与待处理告警/任务；图片生成与 AI 运维助手确保主操作按钮在 `1440×900` 首屏内直接可见。（用户确认）

## Motion

- 仅对交互反馈、抽屉与状态过渡使用 `--motion-fast`（`160ms`）或 `--motion-base`（`200ms`）配 `--ease-out`，不加卡片悬停位移弹跳动画。（Agent 推断）
- `prefers-reduced-motion: reduce` 下取消所有连续动画与过渡位移。（用户确认）

## Available Components

- `frontend/src/main.tsx`：配置 React 19 的 `unstableSetRender` 适配器，保障全局 `message` 等提示浮层正常挂载反馈。（Agent 推断）
- `frontend/src/components/AppShell.tsx`：桌面分组侧栏（内置底部主题与账号区）与移动端顶栏抽屉外壳。（Agent 推断）
- `frontend/src/components/PageHeader.tsx`：紧凑单行页头，支持 `meta` 状态摘要与右侧 `extra` 操作/搜索控件。（Agent 推断）
- `frontend/src/components/MetricStrip.tsx`：连续无嵌套边框的资源指标带，进度条随 75% / 90% 阈值切换语义色。（Agent 推断）
- `frontend/src/components/StatusBadge.tsx`：无边框柔底的状态徽章，清晰区分进行中（信息色旋转图标）与已完成/健康（成功色对勾图标）。（用户确认）
- `frontend/src/components/ResponsiveDataView.tsx`：桌面紧凑表格（单页自动隐藏分页器）与移动端列表视图切换器。（Agent 推断）
- `frontend/src/components/TaskProgress.tsx`：任务进度项，内置一键查看日志按钮与启停控制。（Agent 推断）
- `frontend/src/components/MagpiePanel.tsx`：合并状态与 API Base URL 的单行工具栏网关面板。（Agent 推断）
- `frontend/src/components/ApprovalPanel.tsx` 与 `frontend/src/components/LogViewer.tsx`：受控运维审批面板与等宽日志查看器。（用户确认）

## Sample Pages

以下页面已按本规范完成收敛，可作为后续新增页面的样板参考。（Agent 推断）

- `frontend/src/pages/DashboardPage.tsx`：设备概览工作台（单行硬件条 + 连续指标带 + 双栏主表与异常提醒）。（Agent 推断）
- `frontend/src/pages/DeploymentsPage.tsx`：高频对象管理表（状态分段筛选 + 即时搜索 + 单行层级化行操作）。（Agent 推断）
- `frontend/src/pages/ImagesPage.tsx`：双栏无嵌套创作工作台（左参数与主按钮首屏可达 + 右画布与历史缩略条）。（Agent 推断）
- `frontend/src/pages/DiagnosticsPage.tsx`：双栏运维会话工作区（快捷排查触发 + 内联安全提示 + 首屏完整输入发送栏）。（Agent 推断）
- 其余页面 `frontend/src/pages/ModelsPage.tsx`、`frontend/src/pages/HuggingFacePage.tsx`、`frontend/src/pages/GatewayPage.tsx`、`frontend/src/pages/TasksPage.tsx`、`frontend/src/pages/AuditPage.tsx`、`frontend/src/pages/SettingsPage.tsx`、`frontend/src/pages/LoginPage.tsx`、`frontend/src/pages/ImageSharePage.tsx` 同步沿用共享层规范。（Agent 推断）

## Do Not

- 不在页面中放置常驻大型功能介绍或静态规则横幅挤占首屏主操作，说明信息通过 Tooltip、空状态或内联单行提示呈现。（用户确认）
- 不在 Ant Design `ConfigProvider` 的 `token` 中直接传递 CSS `var(...)` 字符串，避免派生占位符与禁用态文字对比度失真。（Agent 推断）
- 不在共享样式中使用 `!important` 暴力覆盖组件库样式，不在无边框/有边框容器内再叠套多层独立边框卡片。（Agent 推断）
- 不在单屏内并列多枚实心橙色主按钮争抢焦点，不在确认气泡触发器上叠加遮挡按钮的冗长 Tooltip，也不在表格行内把无标签图标或高危删除操作杂乱堆叠。（Agent 推断）
- 危险确认必须写明对象名称与具体影响，保持原有确认输入或二次确认校验逻辑不变。（用户确认）

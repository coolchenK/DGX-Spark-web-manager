import { lazy, Suspense, useEffect, useMemo } from 'react'
import { ConfigProvider, Spin, theme as antdTheme } from 'antd'
import zhCN from 'antd/locale/zh_CN'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'

import { api } from './api/client'
import type { User } from './api/types'
import { AppShell } from './components/AppShell'
import { LoginPage } from './pages/LoginPage'
import { DashboardPage } from './pages/DashboardPage'
import { useAuthStore } from './stores/auth'
import { resolveTheme, useThemeStore } from './stores/theme'
import './styles.css'

const ImageSharePage = lazy(() => import('./pages/ImageSharePage').then(module => ({ default: module.ImageSharePage })))
const ImagesPage = lazy(() => import('./pages/ImagesPage').then((module) => ({ default: module.ImagesPage })))
const ModelsPage = lazy(() => import('./pages/ModelsPage').then((module) => ({ default: module.ModelsPage })))
const HuggingFacePage = lazy(() => import('./pages/HuggingFacePage').then((module) => ({ default: module.HuggingFacePage })))
const DeploymentsPage = lazy(() => import('./pages/DeploymentsPage').then((module) => ({ default: module.DeploymentsPage })))
const GatewayPage = lazy(() => import('./pages/GatewayPage').then((module) => ({ default: module.GatewayPage })))
const DiagnosticsPage = lazy(() => import('./pages/DiagnosticsPage').then((module) => ({ default: module.DiagnosticsPage })))
const TasksPage = lazy(() => import('./pages/TasksPage').then((module) => ({ default: module.TasksPage })))
const AuditPage = lazy(() => import('./pages/AuditPage').then((module) => ({ default: module.AuditPage })))
const SettingsPage = lazy(() => import('./pages/SettingsPage').then((module) => ({ default: module.SettingsPage })))

interface SessionStatus {
  authenticated: boolean
  user: User | null
  csrf_token: string | null
}


function AuthenticatedApp() {
  const user = useAuthStore((state) => state.user)
  const setSession = useAuthStore((state) => state.setSession)
  const clearSession = useAuthStore((state) => state.clearSession)
  const session = useQuery({
    queryKey: ['auth', 'session'],
    queryFn: () => api.get<SessionStatus>('/api/auth/session'),
    enabled: !user,
    retry: false,
  })

  useEffect(() => {
    if (session.data?.authenticated && session.data.user) {
      setSession(session.data.user, session.data.csrf_token ?? '')
    } else if (session.data && !session.data.authenticated) {
      clearSession()
    }
  }, [session.data, setSession, clearSession])

  if (!user && session.isLoading) {
    return (
      <main className="full-page-state" aria-label="正在加载">
        <Spin size="large" />
      </main>
    )
  }
  if (!user) return <LoginPage />

  return (
    <AppShell>
      <Suspense fallback={<main className="route-loading"><Spin /></main>}>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/images" element={<ImagesPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/huggingface" element={<HuggingFacePage />} />
          <Route path="/deployments" element={<DeploymentsPage />} />
          <Route path="/gateway" element={<GatewayPage />} />
          <Route path="/providers" element={<Navigate to="/gateway" replace />} />
          <Route path="/diagnostics" element={<DiagnosticsPage />} />
          <Route path="/tasks" element={<TasksPage />} />
          <Route path="/audit" element={<AuditPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </AppShell>
  )
}


function ThemedApplication() {
  const mode = useThemeStore((state) => state.mode)
  const resolved = resolveTheme(mode)

  useEffect(() => {
    document.documentElement.dataset.theme = resolved
    document.documentElement.style.colorScheme = resolved
  }, [resolved])

  const themeConfig = useMemo(() => {
    const isDark = resolved === 'dark'
    return {
      algorithm: isDark ? antdTheme.darkAlgorithm : antdTheme.defaultAlgorithm,
      token: {
        colorPrimary: isDark ? '#f97316' : '#c2410c',
        colorPrimaryHover: isDark ? '#fb923c' : '#a6360c',
        colorPrimaryActive: isDark ? '#ea580c' : '#9a3412',
        colorInfo: isDark ? '#38bdf8' : '#0284c7',
        colorSuccess: isDark ? '#10b981' : '#047857',
        colorError: isDark ? '#f87171' : '#dc2626',
        colorWarning: isDark ? '#eab308' : '#a16207',
        colorBgBase: isDark ? '#0e0d0c' : '#ffffff',
        colorBgLayout: isDark ? '#0e0d0c' : '#f7f6f4',
        colorBgContainer: isDark ? '#161514' : '#ffffff',
        colorBgElevated: isDark ? '#22201e' : '#ffffff',
        colorFillAlter: isDark ? '#1d1b19' : '#f3f1ee',
        colorText: isDark ? '#f2efec' : '#1c1917',
        colorTextSecondary: isDark ? '#a8a29e' : '#57534e',
        colorTextTertiary: isDark ? '#9d9791' : '#5e5954',
        colorTextQuaternary: isDark ? '#928c86' : '#68635d',
        colorTextPlaceholder: isDark ? '#9b958e' : '#6b655e',
        colorTextDisabled: isDark ? '#928c85' : '#6e6861',
        colorBorder: isDark ? '#2c2926' : '#ddd9d3',
        colorBorderSecondary: isDark ? '#22201d' : '#e9e6e0',
        borderRadius: 6,
        borderRadiusLG: 8,
        borderRadiusSM: 4,
        fontFamily: "Inter, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif",
        fontFamilyCode: "'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace",
        fontSize: 14,
        lineHeight: 1.5,
        wireframe: false,
      },
      components: {
        Layout: {
          bodyBg: isDark ? '#0e0d0c' : '#f7f6f4',
          headerBg: isDark ? '#0e0d0c' : '#f7f6f4',
          siderBg: isDark ? '#121110' : '#efedea',
        },
        Menu: {
          itemBorderRadius: 6,
          itemHeight: 34,
          itemMarginInline: 8,
          itemMarginBlock: 2,
          groupTitleFontSize: 12,
          groupTitleColor: isDark ? '#948e87' : '#5e5954',
          itemColor: isDark ? '#cbc5be' : '#3a3632',
          itemSelectedBg: isDark ? 'rgba(249, 115, 22, 0.14)' : 'rgba(194, 65, 12, 0.10)',
          itemSelectedColor: isDark ? '#fb923c' : '#9a3412',
          itemHoverBg: isDark ? 'rgba(255, 255, 255, 0.05)' : 'rgba(28, 25, 23, 0.04)',
          itemHoverColor: isDark ? '#f2efec' : '#1c1917',
        },
        Card: { borderRadiusLG: 8, headerHeight: 44 },
        Table: {
          headerBorderRadius: 0,
          headerBg: isDark ? '#161514' : '#f6f4f1',
          headerColor: isDark ? '#a8a29e' : '#57534e',
          rowHoverBg: isDark ? 'rgba(255, 255, 255, 0.03)' : 'rgba(28, 25, 23, 0.025)',
          borderColor: isDark ? '#22201d' : '#e9e6e0',
          cellPaddingBlockSM: 10,
          cellPaddingInlineSM: 12,
        },
        Button: {
          borderRadius: 6,
          controlHeight: 34,
          controlHeightSM: 28,
          primaryColor: isDark ? '#120b06' : '#ffffff',
          defaultBg: isDark ? '#1d1b19' : '#ffffff',
          defaultBorderColor: isDark ? '#35312d' : '#d3cec7',
        },
        Input: {
          activeBg: isDark ? '#161514' : '#ffffff',
          hoverBg: isDark ? '#1d1b19' : '#ffffff',
        },
        Select: {
          optionSelectedBg: isDark ? 'rgba(249, 115, 22, 0.16)' : 'rgba(194, 65, 12, 0.10)',
        },
        Tag: { borderRadiusSM: 4 },
        Segmented: {
          trackBg: isDark ? '#161514' : '#ece9e4',
          itemSelectedBg: isDark ? '#292623' : '#ffffff',
          itemColor: isDark ? '#a8a29e' : '#57534e',
          itemSelectedColor: isDark ? '#f2efec' : '#1c1917',
        },
        Drawer: { colorBgElevated: isDark ? '#151413' : '#ffffff' },
        Modal: { contentBg: isDark ? '#181715' : '#ffffff', headerBg: isDark ? '#181715' : '#ffffff' },
      },
    }
  }, [resolved])

  return (
    <ConfigProvider locale={zhCN} theme={themeConfig}>
      <BrowserRouter>
        <Suspense fallback={<main className="full-page-state"><Spin /></main>}>
          <Routes>
            <Route path="/image-studio" element={<ImageSharePage />} />
            <Route path="*" element={<AuthenticatedApp />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </ConfigProvider>
  )
}


export default function App() {
  const queryClient = useMemo(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: { staleTime: 10_000, retry: 1, refetchOnWindowFocus: false },
          mutations: { retry: false },
        },
      }),
    [],
  )

  return (
    <QueryClientProvider client={queryClient}>
      <ThemedApplication />
    </QueryClientProvider>
  )
}

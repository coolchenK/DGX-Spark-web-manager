import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { unstableSetRender } from 'antd'
import App from './App.tsx'

unstableSetRender((node, container) => {
  const host = container as Element & { _reactRoot?: ReturnType<typeof createRoot> }
  host._reactRoot ||= createRoot(container)
  host._reactRoot.render(node)
  return async () => {
    await new Promise((resolve) => setTimeout(resolve, 0))
    host._reactRoot?.unmount()
    delete host._reactRoot
  }
})

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

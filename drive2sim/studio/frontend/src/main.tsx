// Điểm vào của giao diện Studio. Font đóng gói kèm (không tải từ mạng), vì Studio có thể
// chạy trên máy GPU không có internet.
// Chữ giao diện dùng font hệ thống; font mono đóng gói chỉ dành cho log và mã.
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { ToastProvider } from "./components/ui";
import { I18nProvider } from "./i18n";
import { LiveProvider } from "./live";
import "./styles.css";
import "./workspace.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <I18nProvider>
      <ToastProvider>
        <LiveProvider>
          <App />
        </LiveProvider>
      </ToastProvider>
    </I18nProvider>
  </StrictMode>,
);

import { Download, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { api, asApiError, post, type ApiError } from "../api/client";
import { useI18n } from "../i18n";
import { ColabAccount } from "./ColabAccount";
import type { ColabSetupStatus } from "./ColabSetup";
import { ErrorBox } from "./ui";

type Install = { state: string; log: string };

export function InstallColab({ onDone }: { onDone: () => void }) {
  const { t } = useI18n();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const install = async () => {
    setBusy(true);
    setError(null);
    try {
      let job = await post<Install>("/api/libraries/colab-cli/install");
      while (job.state === "running") {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        job = await api<Install>("/api/environment/install");
      }
      if (job.state !== "succeeded") throw new Error(job.log || job.state);
      onDone();
    } catch (err) {
      setError(asApiError(err));
    } finally {
      setBusy(false);
    }
  };
  return <><button className="btn sm" type="button" disabled={busy} onClick={() => void install()}>
    <Download size={15} />{t(busy ? "env.install.starting" : "colab.account.install_cli")}
  </button><ErrorBox error={error} /></>;
}

export function DrivePrerequisites({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  const [status, setStatus] = useState<ColabSetupStatus | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const check = useCallback(async () => {
    setError(null);
    try { setStatus(await api<ColabSetupStatus>("/api/colab/setup/status")); }
    catch (err) { setError(asApiError(err)); }
  }, []);
  useEffect(() => { void check(); }, [check]);
  if (error) return <><ErrorBox error={error} /><button type="button" className="btn sm" onClick={check}><RefreshCw size={15} />{t("colab.setup.check")}</button></>;
  if (!status) return <span className="small muted" role="status">{t("colab.setup.checking")}</span>;
  if (!status.cli.installed) return <InstallColab onDone={check} />;
  if (!status.account.ok) return <ColabAccount onChanged={check} />;
  return <>{children}</>;
}

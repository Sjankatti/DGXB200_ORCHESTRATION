import React, { createContext, useContext, useEffect, useState } from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Navigate, NavLink, Route, Routes } from "react-router-dom";
import "./index.css";
import { api, isAdmin, isFaculty, ROLES, token, User } from "./api";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import Datasets from "./pages/Datasets";
import DatasetDetail from "./pages/DatasetDetail";
import Projects from "./pages/Projects";
import Training from "./pages/Training";
import JobDetail from "./pages/JobDetail";
import Models from "./pages/Models";
import Gpu from "./pages/Gpu";
import Users from "./pages/Users";
import Account from "./pages/Account";
import Later from "./pages/Later";
import GpuRequest from "./pages/GpuRequest";
import Sessions from "./pages/Sessions";
import Infra from "./pages/Infra";
import Usage from "./pages/Usage";
import Policies from "./pages/Policies";
import Pipeline, { Deployments, PipelineIndex } from "./pages/Pipeline";
import Llm from "./pages/Llm";
import Demo from "./pages/Demo";

type Ctx = { user: User | null; setUser: (u: User | null) => void; logout: () => void };
export const AuthCtx = createContext<Ctx>({ user: null, setUser: () => {}, logout: () => {} });
export const useAuth = () => useContext(AuthCtx);

const NAV: [string, string, number?][] = [
  ["/", "Dashboard"], ["/demo", "Pipeline demo"], ["/gpu/request", "Request GPU"], ["/sessions", "My GPU sessions"], ["/usage", "Usage & billing"], ["/datasets", "Dataset Management"], ["/training", "Model Training"], ["/pipeline", "ONNX · TensorRT pipeline"],
  ["/triton", "Triton Inference"], ["/llm", "LLM chat & hosting"],
  ["/finetune", "LLM Fine-Tuning", 5], ["/models", "Model Registry"], ["/gpu", "Training GPU monitor"], ["/api-playground", "API Playground"],
  ["/projects", "Projects"], ["/account", "My account & API keys"],
];

function Shell() {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const links = [...NAV, ...(isAdmin(user) ? [["/infra", "GPU infrastructure"], ["/policies", "GPU policies"], ["/users", "User Management"], ["/admin", "Administration"]] as [string, string][]
    : isFaculty(user) ? [["/policies", "Student GPU quotas"]] as [string, string][] : [])];
  return (
    <div className="min-h-screen md:flex">
      <aside className={`bg-panel text-gray-200 md:w-64 md:min-h-screen md:block ${open ? "block" : "hidden"} md:sticky md:top-0`}>
        <div className="px-5 py-5 border-b border-white/10">
          <div className="text-lg font-semibold text-white">AI <span className="text-brand">Factory</span></div>
          <div className="text-xs text-gray-400 mt-0.5">Train · Optimise · Serve</div>
        </div>
        <nav className="py-3">
          {links.map(([to, label, phase]) => (
            <NavLink key={to} to={to} end={to === "/" || to === "/gpu"} onClick={() => setOpen(false)}
              className={({ isActive }) => `flex items-center justify-between px-5 py-2 text-sm ${isActive ? "bg-white/10 text-white border-l-2 border-brand" : "hover:bg-white/5 border-l-2 border-transparent"}`}>
              <span>{label}</span>{phase && <span className="text-[10px] text-gray-500">Phase {phase}</span>}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="flex-1 min-w-0">
        <header className="bg-white border-b border-gray-200 px-4 md:px-8 py-3 flex items-center gap-3">
          <button className="btn md:hidden" onClick={() => setOpen(!open)} aria-label="Menu">☰</button>
          <div className="flex-1" />
          <div className="text-right text-sm"><div className="font-medium">{user?.full_name}</div><div className="text-xs text-gray-500">{ROLES[user?.role || ""]}</div></div>
          <button className="btn" onClick={logout}>Sign out</button>
        </header>
        <main className="px-4 md:px-8 py-6 max-w-[1400px]">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/datasets/:id" element={<DatasetDetail />} />
            <Route path="/training" element={<Training />} />
            <Route path="/training/:id" element={<JobDetail />} />
            <Route path="/models" element={<Models />} />
            <Route path="/gpu" element={<Gpu />} />
            <Route path="/gpu/request" element={<GpuRequest />} />
            <Route path="/sessions" element={<Sessions />} />
            <Route path="/usage" element={<Usage />} />
            <Route path="/infra" element={isAdmin(user) ? <Infra /> : <Navigate to="/" />} />
            <Route path="/policies" element={isAdmin(user) || isFaculty(user) ? <Policies /> : <Navigate to="/" />} />
            <Route path="/projects" element={<Projects />} />
            <Route path="/account" element={<Account />} />
            <Route path="/users" element={isAdmin(user) ? <Users /> : <Navigate to="/" />} />
            <Route path="/admin" element={isAdmin(user) ? <Users tab="audit" /> : <Navigate to="/" />} />
            <Route path="/api-playground" element={<Later kind="api" />} />
            <Route path="/demo" element={<Demo />} />
            <Route path="/pipeline" element={<PipelineIndex />} />
            <Route path="/pipeline/:vid" element={<Pipeline />} />
            <Route path="/onnx" element={<Navigate to="/pipeline" />} />
            <Route path="/tensorrt" element={<Navigate to="/pipeline" />} />
            <Route path="/triton" element={<Deployments />} />
            <Route path="/llm" element={<Llm />} />
            <Route path="/finetune" element={<Later kind="finetune" />} />
            <Route path="*" element={<Navigate to="/" />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

function App() {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);
  const logout = () => { api("/api/auth/logout", { method: "POST" }).catch(() => {}); token.set(""); setUser(null); };
  useEffect(() => {
    const off = () => setUser(null);
    window.addEventListener("aif-logout", off);
    if (token.get()) api<User>("/api/auth/me").then(setUser).catch(() => {}).finally(() => setReady(true));
    else setReady(true);
    return () => window.removeEventListener("aif-logout", off);
  }, []);
  if (!ready) return null;
  return (
    <AuthCtx.Provider value={{ user, setUser, logout }}>
      <BrowserRouter>{user ? <Shell /> : <Login />}</BrowserRouter>
    </AuthCtx.Provider>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);

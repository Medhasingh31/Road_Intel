import React, { useState, useRef, useEffect } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  Map,
  Compass,
  Tag,
  GitMerge,
  Layers,
  ChevronDown,
  Lock,
  Check
} from 'lucide-react';
import { useProject } from '../context/ProjectContext';

interface ModuleSwitcherProps {
  forceUnlocked?: boolean;
}

const MODULES = [
  { label: 'Analysis Workspace', path: '/analysis', icon: Map, requiresAnalysis: false },
  { label: 'New Route Discovery', path: '/routes', icon: Compass, requiresAnalysis: true },
  { label: 'Road Classification', path: '/classification', icon: Tag, requiresAnalysis: true },
  { label: 'Network Intelligence', path: '/network', icon: GitMerge, requiresAnalysis: true },
  { label: 'Comparison Mode', path: '/comparison', icon: Layers, requiresAnalysis: true },
];

export default function ModuleSwitcher({ forceUnlocked = false }: ModuleSwitcherProps) {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();
  const { activeProject } = useProject();
  const ref = useRef<HTMLDivElement>(null);

  const hasAnalyzedImages =
    forceUnlocked ||
    Boolean(activeProject?.images?.some((img) => img.has_analysis && img.analysis_job_id));

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#1f242c] bg-gray-900/60 hover:border-emerald-500/40 text-[10px] font-mono font-semibold text-gray-300 hover:text-white transition-colors cursor-pointer uppercase tracking-wider"
      >
        <span>Modules</span>
        <ChevronDown className={`h-3 w-3 text-gray-400 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div className="absolute right-0 top-full mt-1.5 w-56 bg-[#0d1218] border border-[#1f242c] rounded-lg shadow-2xl py-1.5 z-50">
          <div className="px-3 py-1 text-[9px] font-mono font-bold text-gray-500 uppercase tracking-widest">
            Switch Module
          </div>
          {MODULES.map((m) => {
            const Icon = m.icon;
            const isCurrent = location.pathname === m.path;
            const locked = m.requiresAnalysis && !hasAnalyzedImages;
            return (
              <button
                key={m.path}
                type="button"
                disabled={locked}
                title={locked ? 'Run Analysis Workspace on at least one image first' : m.label}
                onClick={() => {
                  if (locked) return;
                  setOpen(false);
                  if (!isCurrent) navigate(m.path);
                }}
                className={`w-full flex items-center justify-between px-3 py-2 text-xs transition-colors ${
                  isCurrent
                    ? 'bg-emerald-500/15 text-emerald-300 font-semibold cursor-default'
                    : locked
                      ? 'text-gray-600 cursor-not-allowed opacity-60'
                      : 'text-gray-300 hover:bg-gray-800/70 hover:text-white cursor-pointer'
                }`}
              >
                <span className="flex items-center gap-2 truncate">
                  <Icon className={`h-3.5 w-3.5 shrink-0 ${
                    isCurrent ? 'text-emerald-400' : locked ? 'text-gray-600' : 'text-gray-400'
                  }`} />
                  <span className="truncate">{m.label}</span>
                </span>
                {isCurrent ? (
                  <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                ) : locked ? (
                  <Lock className="h-3 w-3 text-gray-600 shrink-0" />
                ) : null}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Lock, ArrowRight, Map } from 'lucide-react';
import { useProject } from '../context/ProjectContext';

interface AnalysisRequiredGateProps {
  moduleName: string;
  children: React.ReactNode;
}

export default function AnalysisRequiredGate({ moduleName, children }: AnalysisRequiredGateProps) {
  const navigate = useNavigate();
  const { activeProject, isLoading } = useProject();

  if (isLoading) {
    return (
      <div className="flex h-screen items-center justify-center bg-[#070a0e] text-[#c9d1d9] font-mono text-xs">
        Loading project workspace...
      </div>
    );
  }

  const hasAnalyzedImages = Boolean(
    activeProject?.images?.some((img) => img.has_analysis && img.analysis_job_id)
  );

  if (hasAnalyzedImages) {
    return <>{children}</>;
  }

  return (
    <div className="flex h-screen items-center justify-center bg-[#070a0e] text-[#c9d1d9] p-6 font-sans">
      <div className="max-w-md w-full bg-[#0b0f14] border border-[#1f242c] rounded-lg p-8 text-center space-y-5 shadow-2xl">
        <div className="mx-auto w-12 h-12 rounded-lg bg-emerald-500/10 border border-emerald-500/25 flex items-center justify-center">
          <Lock className="h-5 w-5 text-emerald-400" />
        </div>

        <div className="space-y-2">
          <span className="text-[10px] font-bold tracking-widest text-emerald-400 font-mono uppercase">
            Analysis Required
          </span>
          <h2 className="text-lg font-semibold text-white">
            {moduleName}
          </h2>
          <p className="text-xs text-gray-400 leading-relaxed">
            {activeProject ? (
              <>
                Run road extraction in the <span className="text-white font-medium">Analysis Workspace</span> for{' '}
                <span className="text-emerald-400 font-medium">{activeProject.name}</span> before opening this module.
              </>
            ) : (
              <>Select or create a project and run road extraction in the Analysis Workspace first.</>
            )}
          </p>
        </div>

        <div className="flex flex-col gap-2.5 pt-2">
          <button
            onClick={() => navigate('/analysis')}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded bg-emerald-500 hover:bg-emerald-600 text-[#070a0e] text-xs font-bold tracking-wider uppercase transition-colors cursor-pointer"
          >
            <Map className="h-4 w-4" />
            <span>Go to Analysis Workspace</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={() => navigate('/project/new')}
            className="w-full py-2 px-4 rounded border border-[#1f242c] hover:border-gray-700 text-gray-400 hover:text-white text-xs font-semibold transition-colors cursor-pointer"
          >
            ← Back to Projects
          </button>
        </div>
      </div>
    </div>
  );
}

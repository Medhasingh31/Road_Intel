import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useProject } from '../context/ProjectContext';
import { 
  Map, 
  Compass, 
  Tag, 
  GitMerge, 
  Layers, 
  FolderOpen, 
  Check, 
  Folder,
  ArrowRight,
  Trash2,
  Lock
} from 'lucide-react';
import '../features/auth/login.css';

export default function CreateProject() {
  const navigate = useNavigate();
  const { 
    projects, 
    activeProject, 
    selectProject, 
    createProject,
    deleteProject,
    isLoading 
  } = useProject();

  const [name, setName] = useState('');
  const [studyArea, setStudyArea] = useState('');
  const [description, setDescription] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [deletingProjectId, setDeletingProjectId] = useState<string | null>(null);

  const handleDeleteProject = async (e: React.MouseEvent, projectId: string, projectName: string) => {
    e.stopPropagation();
    setDeletingProjectId(projectId);
    setError(null);
    setSuccessMsg(null);
    try {
      await deleteProject(projectId);
      setSuccessMsg(`Project "${projectName}" deleted.`);
    } catch (err: any) {
      setError(err.message || 'Failed to delete project.');
    } finally {
      setDeletingProjectId(null);
    }
  };

  const hasAnalyzedImages = Boolean(
    activeProject?.images?.some((img) => img.has_analysis && img.analysis_job_id)
  );

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;

    setIsSubmitting(true);
    setError(null);
    setSuccessMsg(null);

    try {
      const created = await createProject(
        name.trim(), 
        studyArea.trim() || 'Regional Area', 
        description.trim()
      );
      setSuccessMsg(`Project "${created.name}" initialized successfully! Select a feature below to begin.`);
      setName('');
      setStudyArea('');
      setDescription('');
    } catch (err: any) {
      setError(err.message || 'Failed to create project.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const featureModules = [
    { label: 'Analysis Workspace', path: '/analysis', icon: Map, desc: 'AI-assisted road segment extraction', requiresAnalysis: false },
    { label: 'New Route Discovery', path: '/routes', icon: Compass, desc: 'Feasible route planning & terrain-guided routing', requiresAnalysis: true },
    { label: 'Road Classification', path: '/classification', icon: Tag, desc: 'Surface quality & segment tier classification', requiresAnalysis: true },
    { label: 'Network Intelligence', path: '/network', icon: GitMerge, desc: 'Topological analysis & road network graph diagnostics', requiresAnalysis: true },
    { label: 'Comparison Mode', path: '/comparison', icon: Layers, desc: 'Temporal baseline vs after imagery comparison diff', requiresAnalysis: true }
  ];

  return (
    <main className="roadintel-login-page" style={{ flexDirection: 'row', display: 'flex' }}>
      <div className="roadintel-branding-panel">
        <div className="roadintel-branding-image" />
        <div className="roadintel-branding-overlay" />
      </div>

      {/* LEFT SIDEBAR: Project Creation Form */}
      <section 
        className="roadintel-form-panel" 
        style={{ 
          width: '38%', 
          marginLeft: 0, 
          height: '100vh', 
          overflowY: 'auto',
          justifyContent: 'flex-start',
          padding: '40px 32px'
        }}
      >
        <div className="roadintel-form-wrap" style={{ width: '100%', height: 'auto', padding: '0', background: 'transparent', border: 'none', boxShadow: 'none' }}>
          <div className="roadintel-wordmark" style={{ marginBottom: '32px' }}>
            <span className="roadintel-wordmark-icon">
              <span />
              <span />
              <span />
            </span>
            <span>ROADINTEL</span>
          </div>

          <div className="roadintel-form-heading" style={{ marginBottom: '24px' }}>
            <span className="roadintel-eyebrow">WORKSPACE SETUP</span>
            <h2>Initialize Project</h2>
            <p>Create a new road network workspace to load and analyze imagery.</p>
          </div>

          <form className="roadintel-login-form" onSubmit={handleSubmit} noValidate style={{ gap: '20px' }}>
            <div className="roadintel-field">
              <label>Project Name *</label>
              <input
                type="text"
                required
                placeholder="e.g., Highland Highway Survey"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>

            <div className="roadintel-field">
              <label>Study Area / Region</label>
              <input
                type="text"
                placeholder="e.g., North Province Grid A"
                value={studyArea}
                onChange={(e) => setStudyArea(e.target.value)}
              />
            </div>

            <div className="roadintel-field">
              <label>Description / Notes</label>
              <input
                type="text"
                placeholder="Optional project details..."
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>

            {error && <p className="roadintel-login-error" role="alert">{error}</p>}
            {successMsg && <p style={{ color: '#17E97A', font: '11px var(--font-mono)', margin: '0' }} role="alert">{successMsg}</p>}

            <button 
              className="roadintel-submit" 
              type="submit" 
              disabled={isSubmitting || !name.trim()}
              style={{ minHeight: '44px', borderRadius: '4px' }}
            >
              {isSubmitting ? 'Initializing...' : 'Create Project'}
            </button>
            
            <button 
              type="button" 
              onClick={() => navigate('/overview')}
              className="roadintel-submit"
              style={{ background: 'transparent', border: '1px solid #29343d', color: '#9aabb4', marginTop: '-8px', minHeight: '44px', borderRadius: '4px' }}
            >
              Back to Home
            </button>
          </form>

          <p className="roadintel-form-footer" style={{ marginTop: '48px', textAlign: 'left' }}>
            RoadIntel GeoAI Engine <span>·</span> v1.0
          </p>
        </div>
      </section>

      {/* RIGHT SIDEBAR: Current Projects & Features Navigation */}
      <section 
        style={{ 
          width: '62%', 
          height: '100vh', 
          zIndex: 2, 
          overflowY: 'auto',
          background: 'rgba(6, 9, 15, 0.72)',
          backdropFilter: 'blur(12px)',
          borderLeft: '1px solid rgba(85, 224, 193, 0.15)',
          padding: '48px 56px',
          boxSizing: 'border-box',
          display: 'flex',
          flexDirection: 'column',
          gap: '40px'
        }}
      >
        {/* Section 1: CURRENT PROJECTS */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <span className="roadintel-eyebrow" style={{ color: '#8fa5b1' }}>WORKSPACE CONTEXT</span>
              <h3 style={{ margin: '4px 0 0', color: '#f6f8fa', fontSize: '20px', fontWeight: 500, letterSpacing: '-0.02em' }}>
                Current Projects
              </h3>
            </div>
            <span style={{ font: '10px var(--font-mono)', color: '#8fa5b1', background: 'rgba(85, 224, 193, 0.1)', border: '1px solid rgba(85, 224, 193, 0.2)', padding: '4px 10px', borderRadius: '4px' }}>
              {projects.length} TOTAL PROJECTS
            </span>
          </div>

          {isLoading ? (
            <div style={{ color: '#8fa5b1', font: '12px var(--font-mono)', padding: '24px 0' }}>Loading projects...</div>
          ) : (
            <div 
              style={{ 
                display: 'grid', 
                gridTemplateColumns: 'repeat(auto-fill, minmax(240px, 1fr))', 
                gap: '16px',
                maxHeight: '260px',
                overflowY: 'auto',
                paddingRight: '6px'
              }}
            >
              {projects.map((p) => {
                const isActive = activeProject?.id === p.id;
                const isDeleting = deletingProjectId === p.id;
                return (
                  <div
                    key={p.id}
                    onClick={() => {
                      selectProject(p.id);
                      setSuccessMsg(null);
                    }}
                    style={{
                      padding: '16px',
                      borderRadius: '8px',
                      background: isActive ? 'rgba(23, 233, 122, 0.05)' : 'rgba(13, 20, 30, 0.4)',
                      border: isActive ? '1px solid #17E97A' : '1px solid #1f242c',
                      cursor: 'pointer',
                      transition: 'all 0.2s ease',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'space-between',
                      minHeight: '110px',
                      boxShadow: isActive ? '0 0 15px rgba(23, 233, 122, 0.1)' : 'none',
                      opacity: isDeleting ? 0.5 : 1
                    }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', marginBottom: '6px' }}>
                        <div style={{ color: isActive ? '#17E97A' : '#f6f8fa', fontSize: '13px', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={p.name}>
                          {p.name}
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexShrink: 0 }}>
                          {isActive && <Check className="h-4 w-4 text-[#17E97A] shrink-0" />}
                          <button
                            type="button"
                            disabled={isDeleting}
                            title={`Delete project "${p.name}"`}
                            aria-label={`Delete project ${p.name}`}
                            onClick={(e) => handleDeleteProject(e, p.id, p.name)}
                            style={{
                              background: 'transparent',
                              border: 'none',
                              color: '#687780',
                              padding: '2px',
                              cursor: isDeleting ? 'wait' : 'pointer',
                              display: 'flex',
                              alignItems: 'center',
                              borderRadius: '4px'
                            }}
                            className="hover:text-red-400 transition-colors"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                      <div style={{ color: '#8fa5b1', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <Folder className="h-3 w-3 text-gray-500" />
                        <span className="truncate">{p.studyArea || 'Regional Area'}</span>
                      </div>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid #1f242c', paddingTop: '8px', marginTop: '8px' }}>
                      <span style={{ fontSize: '10px', color: '#687780' }}>
                        {p.images?.length || 0} imagery scenes
                      </span>
                      {isActive && (
                        <span style={{ font: '9px var(--font-mono)', color: '#17E97A', background: 'rgba(23, 233, 122, 0.15)', padding: '1px 6px', borderRadius: '3px', fontWeight: 'bold' }}>
                          ACTIVE
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Section 2: GO TO platform features */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', borderTop: '1px solid rgba(85, 224, 193, 0.15)', paddingTop: '32px' }}>
          <div>
            <span className="roadintel-eyebrow" style={{ color: '#17E97A' }}>GO TO →</span>
            <h3 style={{ margin: '4px 0 0', color: '#f6f8fa', fontSize: '20px', fontWeight: 500, letterSpacing: '-0.02em' }}>
              Platform Feature Modules
            </h3>
            {activeProject ? (
              <p style={{ margin: '6px 0 0', color: '#8fa5b1', fontSize: '12px' }}>
                Open features for the selected project: <strong style={{ color: '#17E97A' }}>{activeProject.name}</strong>
              </p>
            ) : (
              <p style={{ margin: '6px 0 0', color: '#ff8a86', fontSize: '12px' }}>
                Please create or select a project to proceed.
              </p>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {featureModules.map((f) => {
              const Icon = f.icon;
              const unlocked = Boolean(activeProject && (!f.requiresAnalysis || hasAnalyzedImages));
              return (
                <div
                  key={f.path}
                  onClick={() => {
                    if (unlocked) {
                      navigate(f.path);
                    }
                  }}
                  title={!activeProject ? 'Create or select a project first' : !unlocked ? 'Run Analysis Workspace on at least one image first' : undefined}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '16px 24px',
                    borderRadius: '8px',
                    background: unlocked ? 'rgba(13, 20, 30, 0.5)' : 'rgba(13, 20, 30, 0.2)',
                    border: '1px solid #1f242c',
                    cursor: unlocked ? 'pointer' : 'not-allowed',
                    opacity: unlocked ? 1 : 0.5,
                    transition: 'all 0.2s ease',
                    boxShadow: 'inset 0 1px 0 rgba(255,255,255,0.02)'
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                    <div style={{
                      padding: '10px',
                      borderRadius: '6px',
                      background: 'rgba(23, 233, 122, 0.08)',
                      border: '1px solid rgba(23, 233, 122, 0.15)',
                      color: '#17E97A'
                    }}>
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <h4 style={{ margin: 0, color: '#f6f8fa', fontSize: '13px', fontWeight: 600 }}>{f.label}</h4>
                      <p style={{ margin: '3px 0 0', color: '#687780', fontSize: '11px' }}>{f.desc}</p>
                    </div>
                  </div>
                  {activeProject && (
                    unlocked ? (
                      <div style={{ color: '#17E97A', display: 'flex', alignItems: 'center', gap: '4px', fontSize: '11px', fontWeight: 600, fontFamily: 'monospace' }}>
                        <span>OPEN</span>
                        <ArrowRight className="h-4 w-4" />
                      </div>
                    ) : (
                      <div style={{ color: '#687780', display: 'flex', alignItems: 'center', gap: '4px', fontSize: '10px', fontWeight: 600, fontFamily: 'monospace' }}>
                        <Lock className="h-3.5 w-3.5" />
                        <span>ANALYZE FIRST</span>
                      </div>
                    )
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </section>
    </main>
  );
}

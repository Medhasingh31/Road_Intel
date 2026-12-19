import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ProjectProvider } from './context/ProjectContext';
import { TransitionProvider } from './context/TransitionContext';
import GlobalTransitionOverlay from './features/intro/GlobalTransitionOverlay';
import LandingOverview from './pages/LandingOverview';
import CreateProject from './pages/CreateProject';
import AnalysisWorkspace from './pages/AnalysisWorkspace';
import NewRouteDiscovery from './pages/NewRouteDiscovery';
import RoadClassification from './pages/RoadClassification';
import NetworkIntelligence from './pages/NetworkIntelligence';
import ComparisonMode from './pages/ComparisonMode';
import LoginPage from './features/auth/LoginPage';
import IntroSequence from './features/intro/IntroSequence';

function App() {
  return (
    <BrowserRouter>
      <TransitionProvider>
        <GlobalTransitionOverlay />
        <ProjectProvider>
          <Routes>
            <Route path="/" element={<LoginPage />} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/intro" element={<IntroSequence />} />
            <Route path="/overview" element={<LandingOverview />} />
            <Route path="/project/new" element={<CreateProject />} />
            <Route path="/analysis" element={<AnalysisWorkspace />} />
            <Route path="/routes" element={<NewRouteDiscovery />} />
            <Route path="/classification" element={<RoadClassification />} />
            <Route path="/network" element={<NetworkIntelligence />} />
            <Route path="/comparison" element={<ComparisonMode />} />
            <Route path="*" element={<Navigate to="/overview" replace />} />
          </Routes>
        </ProjectProvider>
      </TransitionProvider>
    </BrowserRouter>
  );
}

export default App;

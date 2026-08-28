import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { ProjectProvider } from './context/ProjectContext';
import AppShell from './components/AppShell';
import LandingOverview from './pages/LandingOverview';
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
      <Routes>
        <Route path="/" element={<LoginPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/intro" element={<IntroSequence />} />
        <Route path="*" element={<ProjectProvider><AppShell><Routes>
          <Route path="/overview" element={<LandingOverview />} />
          <Route path="/workspace" element={<AnalysisWorkspace />} />
          <Route path="/discovery" element={<NewRouteDiscovery />} />
          <Route path="/classification" element={<RoadClassification />} />
          <Route path="/intelligence" element={<NetworkIntelligence />} />
          <Route path="/comparison" element={<ComparisonMode />} />
        </Routes></AppShell></ProjectProvider>} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;


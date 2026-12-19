import React, { createContext, useContext, useState } from 'react';

export type TransitionState =
  | 'idle'
  | 'button-transforming'
  | 'revealing-gradual-init'
  | 'revealing-gradual'
  | 'revealing-rapid'
  | 'playing-fullscreen'
  | 'settled'
  | 'sliding'
  | 'completed';

interface TransitionContextType {
  state: TransitionState;
  buttonCenter: { x: number; y: number };
  maxRadius: number;
  startTransition: (center: { x: number; y: number }, radius: number) => void;
  setStage: (stage: TransitionState) => void;
  resetTransition: () => void;
}

const TransitionContext = createContext<TransitionContextType | undefined>(undefined);

export function TransitionProvider({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState<TransitionState>('idle');
  const [buttonCenter, setButtonCenter] = useState({ x: 0, y: 0 });
  const [maxRadius, setMaxRadius] = useState(0);

  const startTransition = (center: { x: number; y: number }, radius: number) => {
    setButtonCenter(center);
    setMaxRadius(radius);
    setState('revealing-gradual-init');
  };

  const setStage = (stage: TransitionState) => {
    setState(stage);
  };

  const resetTransition = () => {
    setState('idle');
  };

  return (
    <TransitionContext.Provider value={{ state, buttonCenter, maxRadius, startTransition, setStage, resetTransition }}>
      {children}
    </TransitionContext.Provider>
  );
}

export function useTransition() {
  const context = useContext(TransitionContext);
  if (!context) {
    throw new Error('useTransition must be used within a TransitionProvider');
  }
  return context;
}

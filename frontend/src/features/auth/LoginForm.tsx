import { FormEvent, useId, useState } from 'react';
import { useNavigate } from 'react-router-dom';

export type AuthSubmitHandler = (credentials: { email: string; password: string }) => Promise<void>;

interface LoginFormProps {
  onSubmit?: AuthSubmitHandler;
  onSuccess?: () => void;
}

export default function LoginForm({ onSubmit, onSuccess }: LoginFormProps) {
  const navigate = useNavigate();
  const emailId = useId();
  const passwordId = useId();
  const errorId = useId();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError(null);
    setIsLoading(true);

    try {
      if (onSubmit) {
        await onSubmit({ email: email.trim(), password });
      } else {
        // Temporary frontend-only mode: any non-empty credentials are accepted.
        await Promise.resolve();
      }
      
      if (onSuccess) {
        onSuccess();
      } else {
        navigate('/intro');
      }
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : 'Unable to sign in. Please try again.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <form className="roadintel-login-form" onSubmit={handleSubmit} noValidate>
      <div className="roadintel-field">
        <label htmlFor={emailId}>Email address</label>
        <input
          id={emailId}
          name="email"
          type="email"
          autoComplete="email"
          placeholder="you@organisation.com"
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          required
        />
      </div>

      <div className="roadintel-field">
        <div className="roadintel-password-label">
          <label htmlFor={passwordId}>Password</label>
          <a href="#forgot-password" className="roadintel-muted-link">Forgot password?</a>
        </div>
        <input
          id={passwordId}
          name="password"
          type="password"
          autoComplete="current-password"
          placeholder="Enter your password"
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          aria-describedby={error ? errorId : undefined}
          required
        />
      </div>

      {error && <p id={errorId} className="roadintel-login-error" role="alert">{error}</p>}

      <button className="roadintel-submit" type="submit" disabled={isLoading} aria-describedby={error ? errorId : undefined}>
        {isLoading ? <span className="roadintel-spinner" aria-label="Signing in" /> : 'Sign in'}
      </button>
    </form>
  );
}

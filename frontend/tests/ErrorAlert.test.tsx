import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { ErrorAlert } from '@/components/ErrorAlert';
import { PREDICTION_UNAVAILABLE_MESSAGE } from '@/lib/validation';

describe('ErrorAlert', () => {
  it('displays exact failure message and calls onRetry when clicked', async () => {
    const user = userEvent.setup();
    const onRetry = vi.fn();

    render(<ErrorAlert message={PREDICTION_UNAVAILABLE_MESSAGE} onRetry={onRetry} />);

    expect(screen.getByRole('alert')).toBeInTheDocument();
    expect(screen.getByText(PREDICTION_UNAVAILABLE_MESSAGE)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /try again/i }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});

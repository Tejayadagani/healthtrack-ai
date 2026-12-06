import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { UrgentBanner } from '@/components/UrgentBanner';

describe('UrgentBanner', () => {
  it('renders urgent medical care warning', () => {
    render(<UrgentBanner />);

    expect(screen.getByRole('alert')).toBeInTheDocument();
    expect(screen.getByText(/seek urgent medical care/i)).toBeInTheDocument();
  });
});

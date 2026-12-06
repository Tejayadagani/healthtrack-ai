import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { SymptomForm } from '@/components/SymptomForm';
import { EMPTY_SYMPTOMS_MESSAGE } from '@/lib/validation';

describe('SymptomForm', () => {
  it('shows exact empty error for empty, spaces-only, and commas-only submissions', async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    render(<SymptomForm availableSymptoms={[]} isLoading={false} onSubmitSymptoms={onSubmit} />);

    // Empty submit
    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    expect(await screen.findByText(EMPTY_SYMPTOMS_MESSAGE)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();

    // Spaces-only submit
    const input = screen.getByLabelText(/describe your symptoms/i);
    await user.type(input, '   ');
    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    expect(await screen.findByText(EMPTY_SYMPTOMS_MESSAGE)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();

    // Commas-only submit
    await user.clear(input);
    await user.type(input, ',,, ,');
    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    expect(await screen.findByText(EMPTY_SYMPTOMS_MESSAGE)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('fills input when symptom chips are clicked and submits valid symptoms', async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    render(<SymptomForm availableSymptoms={[]} isLoading={false} onSubmitSymptoms={onSubmit} />);

    await user.click(screen.getByRole('button', { name: /itching/i }));
    await user.click(screen.getByRole('button', { name: /skin rash/i }));

    const input = screen.getByLabelText(/describe your symptoms/i) as HTMLInputElement;
    expect(input.value).toBe('Itching, Skin rash');

    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith('Itching, Skin rash');
    });
  });
});

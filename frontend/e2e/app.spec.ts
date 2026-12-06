import { expect, test } from '@playwright/test';

test.describe('HealthTrack AI E2E', () => {
  test('1. shows exact validation error on empty submit', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('button', { name: /check symptoms/i }).click();
    await expect(page.getByText('Please enter at least one symptom')).toBeVisible();
  });

  test('2 & 3. predicts at least 3 conditions, saves result, and displays on Saved page', async ({
    page,
  }) => {
    await page.goto('/');

    const input = page.getByLabel(/describe your symptoms/i);
    await input.fill('itching, skin rash, nodal skin eruptions');
    await page.getByRole('button', { name: /check symptoms/i }).click();

    await expect(page).toHaveURL(/\/results/);
    await expect(page.getByText('Fungal infection').first()).toBeVisible();

    const percentageBadges = page.locator('h2:has-text("#")');
    expect(await percentageBadges.count()).toBeGreaterThanOrEqual(3);

    // Save result
    await page.getByRole('button', { name: /save results/i }).click();
    await expect(page.getByRole('button', { name: /^saved$/i })).toBeVisible();

    // Verify on Saved page and clean up
    await page.getByRole('link', { name: /^saved$/i }).click();
    await expect(page).toHaveURL(/\/saved/);
    await expect(page.getByText('itching, skin rash, nodal skin eruptions')).toBeVisible();

    await page
      .getByRole('button', {
        name: /delete saved result itching, skin rash, nodal skin eruptions/i,
      })
      .first()
      .click();
    await expect(page.getByText('Saved result deleted')).toBeVisible();
  });

  test('4. shows exact failure message when prediction API fails', async ({ page }) => {
    await page.route('**/api/predict', async (route) => {
      await route.fulfill({
        status: 503,
        contentType: 'application/json',
        body: JSON.stringify({
          detail: 'Unable to predict conditions at this time',
          error_code: 'prediction_unavailable',
        }),
      });
    });

    await page.goto('/');
    await page.getByLabel(/describe your symptoms/i).fill('fever, cough');
    await page.getByRole('button', { name: /check symptoms/i }).click();

    await expect(
      page.getByRole('alert').getByText('Unable to predict conditions at this time'),
    ).toBeVisible();
    await expect(page.getByRole('button', { name: /try again/i })).toBeVisible();
  });
});

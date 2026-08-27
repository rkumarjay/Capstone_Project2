# TrustLine - evaluation report

Mode: **rule-based**

## Summary

**classification**
- cases: 33
- correct: 33
- accuracy: 1.0

**routing**
- cases: 33
- agent_selected_correctly: 1.0
- side_effect_correct: 1.0
- routing_success_rate: 1.0
- mean_latency_ms: 0.6

## 1. Classification test-case coverage

33 labelled messages, including deliberately awkward cases (praise wrapping an open issue, an angry status enquiry, a problem phrased as a question).

### Per-label scores

| label             |   precision |   recall |   f1 |   support |
|:------------------|------------:|---------:|-----:|----------:|
| Positive Feedback |           1 |        1 |    1 |         8 |
| Negative Feedback |           1 |        1 |    1 |        15 |
| Query             |           1 |        1 |    1 |        10 |

### Confusion matrix (rows = expected, columns = predicted)

| expected          |   Positive Feedback |   Negative Feedback |   Query |
|:------------------|--------------------:|--------------------:|--------:|
| Positive Feedback |                   8 |                   0 |       0 |
| Negative Feedback |                   0 |                  15 |       0 |
| Query             |                   0 |                   0 |      10 |

### Misclassified

None.

## 2. Agent routing success rate

A case counts as routed successfully only when the right agent ran **and** the database side effect is correct: a complaint inserted an unresolved ticket whose number appears in the reply; a status query reported the status the row actually holds; praise wrote nothing.

| message                                                                  | expected_agent   | actual_agent     | db_action   | routed_successfully   | requirement                                          |
|:-------------------------------------------------------------------------|:-----------------|:-----------------|:------------|:----------------------|:-----------------------------------------------------|
| Thanks for sorting out my net banking login issue.                       | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| Thank you for resolving my credit card issue so quickly.                 | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| Your branch staff were wonderful today, really appreciated the help.     | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| The new mobile app is excellent - transfers are so much faster now.      | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| Kudos to the team that handled my loan paperwork.                        | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| I'm delighted with how the fraud claim was handled.                      | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| Great service on the account upgrade, thank you!                         | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |
| My debit card replacement still hasn't arrived.                          | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| I have been charged twice for the same transaction.                      | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| The mobile app crashes every time I open the transfer screen.            | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| Nobody has responded to my email in two weeks. This is unacceptable.     | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| My UPI payment was debited but never reached the merchant.               | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| The ATM swallowed my card and no one at the branch could help.           | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| My EMI was deducted twice this month.                                    | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| I cannot log in to net banking, the password reset just loops.           | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| My account statement is missing three transactions from last quarter.    | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| Could you check the status of ticket 650932?                             | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| What's the update on ticket 448210?                                      | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| Any news on 771203?                                                      | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| Can you tell me where ticket #305118 has got to?                         | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| What documents do I need to open a fixed deposit?                        | query_handler    | query_handler    | none        | True                  | no status invented for an unknown ticket             |
| What are your branch opening hours on Saturday?                          | query_handler    | query_handler    | none        | True                  | no status invented for an unknown ticket             |
| How long does an international transfer usually take?                    | query_handler    | query_handler    | none        | True                  | no status invented for an unknown ticket             |
| Thanks for the quick reply, but my card still hasn't arrived.            | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| I appreciate the update, though the problem is still not fixed.          | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| This is the third time I'm asking - what is the status of ticket 219847? | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| Ticket 884512 - any progress? It's been three weeks.                     | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| Would you be able to look into why my transfer failed yesterday?         | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| Is there a reason my card was declined at the supermarket?               | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| Thanks! Could you also confirm the status of ticket 552104?              | query_handler    | query_handler    | select      | True                  | no status invented for an unknown ticket             |
| I want to raise a complaint about the service at the Kensington branch.  | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| My reference is 4429106688 and my transfer failed.                       | feedback_handler | feedback_handler | insert      | True                  | ticket inserted, unresolved, and quoted in the reply |
| Just wanted to say the refund came through, thanks for chasing it.       | feedback_handler | feedback_handler | none        | True                  | no database write, no ticket number                  |

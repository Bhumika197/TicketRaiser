# Billing, Payments, and Invoices Guide

## Purpose and Scope
This guide helps support agents resolve common subscription, payment failure, refund, and invoice questions accurately and consistently without granting unauthorized credits or leaking payment data.

## 1. Failed Payments and Retry Schedule
When a recurring card charge fails, the system marks the subscription as "Past Due" and automatically retries the payment on Day 1, Day 3, and Day 7. Common decline reasons include expired card, insufficient funds, incorrect billing ZIP/postal code, or bank fraud blocks. Direct the billing admin to Billing -> Payment Methods to update the card or contact their bank to authorize recurring charges from our merchant descriptor. Once a valid card is saved, clicking "Retry Open Invoice" immediately clears the past-due banner and restores full account access. Accounts are never deleted automatically during the first 14 days past due.

## 2. Duplicate Charges and Pending Authorizations
Customers frequently mistake a temporary bank authorization hold for a duplicate charge after updating their payment method or retrying a failed payment. Pending authorizations normally drop off automatically within 3 to 5 business days depending on the issuing bank. To verify whether a real duplicate settlement occurred, check Billing -> Transaction History using the exact charge date and last four digits of the card. Never ask customers to send full card numbers, CVV codes, or bank passwords over email or chat. If two settled charges exist for the exact same invoice number, escalate to Finance Operations for an immediate duplicate-charge refund.

## 3. Plan Upgrades, Downgrades, and Seat Changes
Upgrades take effect immediately and charge a prorated amount for the remaining days in the current billing cycle. Downgrades take effect at the start of the next renewal date so customers retain paid features through the period they already paid for. Adding new active seats mid-cycle generates a prorated line item on the next invoice (or immediately for enterprise annual contracts). Removing seats reduces the renewal count on the next billing cycle; removing seats does not generate automatic cash refunds for unused partial months unless covered by an enterprise agreement.

## 4. Invoice PDFs, Tax IDs, and Company Details
Billing admins can download historical PDF receipts from Billing -> Invoices. If a customer needs their legal company name, VAT/GST number, or purchase order (PO) number added to future invoices, they can update Billing -> Invoice Details at any time. Updating tax or address fields applies automatically to all future invoices; regenerating an already-issued historical invoice requires Finance approval and typically takes 2 business days.

## 5. Refund Policy and Cancellation Requests
Monthly subscriptions cancelled within 14 days of the initial purchase are eligible for a full refund upon request. Annual plans are eligible for a refund within 30 days of initial activation if usage is below standard limits. After the refund window closes, cancelling stops future auto-renewal while keeping access active until the end of the paid period. Exceptions for documented service outages or billing system errors require Billing Manager sign-off with the affected ticket IDs attached.

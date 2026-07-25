import os
import random
import pandas as pd
import numpy as np

def generate_phishing_dataset(num_samples=1600, output_path="data/phishing_emails.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    random.seed(42)
    np.random.seed(42)

    # Phishing Templates & Keywords
    phishing_subjects = [
        "URGENT: Your account access has been restricted",
        "Action Required: Verify your security credentials now",
        "Security Alert: Unauthorized login attempt detected from unrecognized IP",
        "Invoice Payment Overdue - Click to resolve immediately",
        "Payroll Update: Direct Deposit verification required",
        "Final Notice: Your subscription will expire in 24 hours",
        "Important: Claim your tax refund payment of $1,450.00",
        "IT Service Desk: Password reset request confirmed",
        "Suspicious Activity Detected on your Credit Card Account",
        "Package Delivery Failed: Update address details now",
        "Immediate Action Needed: Update payment method to prevent suspension",
        "You have received a secure encrypted document - Sign in to view",
        "Bonus Payment Notification - Claim your annual employee reward",
        "Office 365: Your mailbox storage capacity has been exceeded",
        "Bank Account Suspended: Re-verify identity immediately"
    ]

    phishing_bodies = [
        "Dear customer, we detected unusual activities on your account. To ensure your account security, please verify your credentials immediately by clicking the secure link below. Failure to do so within 24 hours will result in permanent account termination. http://secure-verify-auth-net.xyz/login?ref=user9982",
        "Urgent Notice! Your recent payment failed due to invalid billing info. Update your payment info now to keep your services active: http://bit.ly/3xX9aPz_billing_update. Do not ignore this email.",
        "We noticed a login to your online portal from an unknown device in Moscow, Russia. If this was not you, reset your security credentials immediately: http://192.168.1.105/auth/reset-pass.php?id=8831",
        "Congratulations! You are eligible for a limited-time compensation package of $2,500. Click here to claim your funds directly to your bank account: http://claim-rewards-gift-2026.top/index.html",
        "Your password will expire today at midnight. To keep your current password and avoid service lockout, click here: http://corporate-sso-portal-login.work/update. Your prompt action is required.",
        "Attention: An attached invoice #INV-9941 is ready for payment. View details and confirm transaction immediately: http://pay-invoice-portal.online/invoice9941",
        "Dear Employee, Human Resources has updated the 2026 salary structure. Please log in to the portal to review your revised pay scale: http://hr-portal-employee-login.xyz/payroll",
        "Warning! Your cloud drive account is over quota. Delete old files or upgrade your plan immediately to prevent data loss: http://cloud-storage-upgrade.site/quota",
        "Your financial institution has locked your debit card due to suspicious attempts. Re-activate your card immediately: http://bank-security-center.click/verify",
        "A wire transfer of $8,900.00 is currently pending approval. Please confirm authorization or reject the transaction: http://wire-transfer-confirm.biz/login",
        "Your package shipment could not be delivered due to incomplete address details. Update your delivery preferences immediately: http://courier-tracking-fix.top/shipment",
        "URGENT NOTICE: Your tax submission requires immediate verification to avoid penalties. Access the official tax portal here: http://tax-refund-portal-auth.info/verify"
    ]

    phishing_urls_pool = [
        "http://secure-verify-auth-net.xyz/login",
        "http://bit.ly/3xX9aPz_billing_update",
        "http://192.168.1.105/auth/reset-pass.php",
        "http://claim-rewards-gift-2026.top/index.html",
        "http://corporate-sso-portal-login.work/update",
        "http://pay-invoice-portal.online/invoice9941",
        "http://hr-portal-employee-login.xyz/payroll",
        "http://bank-security-center.click/verify",
        "http://wire-transfer-confirm.biz/login",
        "http://courier-tracking-fix.top/shipment",
        "http://10.0.0.1/admin/login.php",
        "http://tinyurl.com/y88z9k2l",
        "http://apple-id-verify-security.account-update.site/login",
        "http://paypal-resolution-center-login.xyz/auth"
    ]

    # Legitimate Email Templates & Keywords
    safe_subjects = [
        "Quarterly Team Meeting Agenda & Notes",
        "Project Update: Sprint 14 Deliverables & Roadmap",
        "Weekly Newsletter: Tech Industry Highlights",
        "Invoice #4812 from Acme Corp - Thank you for your business",
        "Your Amazon Order #114-893021-9921 Has Shipped",
        "Calendar Invite: Code Review & Design Architecture Sync",
        "Git Lab: Merge Request #42 Approved",
        "Monthly Performance Analytics Report - July 2026",
        "Discussion: Database Migration Strategy for Q4",
        "Flight Confirmation - San Francisco to Seattle",
        "Receipt for your recent subscription renewal",
        "Welcome to the Engineering Slack Workspace",
        "Feedback request on recent product onboarding",
        "Summary of Client Discovery Call & Action Items",
        "Documentation update for API v2 release"
    ]

    safe_bodies = [
        "Hi team, attached is the updated agenda for our upcoming quarterly planning session next Tuesday at 10 AM PST. Please review the key milestone documents on Confluence before the meeting: https://confluence.company.com/display/PROJ/Q3+Planning. Let me know if you have topics to add.",
        "Hello, your recent order #114-893021-9921 has been processed and shipped via FedEx. You can track your shipment status anytime using your official tracking page: https://www.fedex.com/fedextrack/?trknbr=9988112233. Thank you for shopping with us!",
        "Hi Sarah, thanks for sharing the latest metrics draft. The overall performance looks great, especially the conversion rates in region 2. I left a few comments on line 45 of the shared Google Doc: https://docs.google.com/document/d/1aB2c3D4e5F6/edit. Best regards, John.",
        "Thank you for attending the 2026 DevOps conference! You can access all slide decks, video recordings, and sample code repos on our official resource page: https://devops-conference.org/resources/2026. Hope to see you next year!",
        "Dear subscriber, here is your weekly summary of major software engineering news, open-source highlights, and upcoming webinars. Read the full article on our website: https://www.techdigest.com/newsletters/issue-142.",
        "Hi Alex, please find attached the signed contract and invoice #4812 for services rendered in June. Payment is due within 30 days per our standard terms. If you have questions, reach out to finance@acme.com.",
        "Your subscription to Developer Pro Plan has been successfully renewed. Your card ending in 4092 was charged $29.99. You can manage your account settings at https://account.developerpro.com/billing.",
        "Hi Team, please join us for the monthly engineering tech talk this Thursday at 4 PM. We will discuss microservice resilience patterns. Calendar link: https://calendar.company.com/event?id=99281.",
        "Your flight confirmation for SF to Seattle on August 10 is confirmed. Booking code: ABC123. View your itinerary and seat selection at https://www.alaskaair.com/trips.",
        "Hi Dave, the pull request for fixing issue #104 has been reviewed and merged into main. Automated build pipeline completed with 0 errors. https://github.com/company/repo/pull/42."
    ]

    safe_urls_pool = [
        "https://confluence.company.com/display/PROJ/Q3+Planning",
        "https://www.fedex.com/fedextrack/?trknbr=9988112233",
        "https://docs.google.com/document/d/1aB2c3D4e5F6/edit",
        "https://devops-conference.org/resources/2026",
        "https://www.techdigest.com/newsletters/issue-142",
        "https://account.developerpro.com/billing",
        "https://calendar.company.com/event?id=99281",
        "https://www.alaskaair.com/trips",
        "https://github.com/company/repo/pull/42",
        "https://www.linkedin.com/in/profile",
        "https://stackoverflow.com/questions/123456",
        "https://aws.amazon.com/console"
    ]

    records = []
    half_samples = num_samples // 2

    # Generate Phishing Emails (Label = 1)
    for i in range(half_samples):
        subj = random.choice(phishing_subjects)
        body = random.choice(phishing_bodies)
        url = random.choice(phishing_urls_pool)
        
        # Add random variations
        if random.random() > 0.5:
            body += f" Urgent link: {url}"
        if random.random() > 0.7:
            subj = subj.upper()
        
        records.append({
            "email_id": f"PHISH_{i+1:04d}",
            "subject": subj,
            "body": body,
            "urls": url,
            "label": 1
        })

    # Generate Safe Emails (Label = 0)
    for i in range(half_samples):
        subj = random.choice(safe_subjects)
        body = random.choice(safe_bodies)
        url = random.choice(safe_urls_pool)
        
        # Add random variations
        if random.random() > 0.6:
            body += f" Reference link: {url}"
            
        records.append({
            "email_id": f"SAFE_{i+1:04d}",
            "subject": subj,
            "body": body,
            "urls": url,
            "label": 0
        })

    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset created successfully with {len(df)} samples at '{output_path}'.")
    print(f"Class counts:\n{df['label'].value_counts()}")
    return df

if __name__ == "__main__":
    generate_phishing_dataset()

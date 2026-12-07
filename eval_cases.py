"""Frozen query sets for the synthetic support-ticket search benchmark."""

DEV_CASES: tuple[tuple[str, frozenset[str]], ...] = (
    ("can't log in, authenticator not working", frozenset({"SYN-1001", "SYN-1005"})),
    ("my account is locked after MFA codes", frozenset({"SYN-1001"})),
    ("sign-in keeps failing after repeated authentication challenges", frozenset({"SYN-1001"})),
    ("new phone and lost my 2FA access", frozenset({"SYN-1005"})),
    ("billing charged twice for renewal", frozenset({"SYN-1003"})),
    ("duplicate charge for my subscription renewal", frozenset({"SYN-1003"})),
    ("got two invoices but only renewed once", frozenset({"SYN-1003"})),
    ("payment still pending on my order", frozenset({"SYN-1002"})),
    ("card authorized but order isn't confirmed", frozenset({"SYN-1002"})),
    ("order processing stuck after payment was accepted", frozenset({"SYN-1002"})),
    ("sync hangs on conflicting file after reconnect", frozenset({"SYN-1004"})),
    ("desktop client won't synchronize because of file conflict", frozenset({"SYN-1004"})),
    ("uploads stop after network reconnect and conflict", frozenset({"SYN-1004"})),
    ("HTTP 429 from our integration", frozenset({"SYN-1006"})),
    ("API returns too many requests", frozenset({"SYN-1006"})),
    ("rate limit errors when sending bursts", frozenset({"SYN-1006"})),
    ("account login is locked and my mobile authenticator is broken", frozenset({"SYN-1001", "SYN-1005"})),
    ("I lost access to the authenticator after switching phones", frozenset({"SYN-1005"})),
    ("subscription renewal generated two invoice notices", frozenset({"SYN-1003"})),
    ("where is my order after payment authorization", frozenset({"SYN-1002"})),
    ("desktop sync pauses due file collision", frozenset({"SYN-1004"})),
    ("integration is throttled with too many requests status", frozenset({"SYN-1006"})),
    ("we swapped phones and now can't pass the sign in verification step", frozenset({"SYN-1005"})),
    ("password reset email never arrives", frozenset()),
    ("printer toner keeps smearing", frozenset()),
    ("cancel my flight reservation", frozenset()),
    ("change the color theme on my profile page", frozenset()),
    ("export my spreadsheet as a PDF", frozenset()),
)

# Keep separate from DEV_CASES. Do not use these results to tune the ranker.
HELD_OUT_CASES: tuple[tuple[str, frozenset[str]], ...] = (
    ("A sudden surge of API throttling is rejecting our requests", frozenset({"SYN-1006"})),
    ("payment processor accepted funds but checkout remains incomplete", frozenset({"SYN-1002"})),
    ("I received duplicate invoices for an annual plan", frozenset({"SYN-1003"})),
    ("text message with the login code never came", frozenset({"SYN-1008"})),
    ("authenticator replacement after my handset was lost", frozenset({"SYN-1005"})),
    ("MFA prompts arrive even though nobody is trying to sign in", frozenset({"SYN-1007"})),
    ("software update made my spreadsheet disappear", frozenset()),
    ("delivery tracking stopped updating for my package", frozenset({"SYN-1009"})),
    ("calendar event displays an incorrect time zone", frozenset({"SYN-1010"})),
    ("my workstation cannot connect to office Wi-Fi", frozenset()),
    ("desktop synchronization pauses at a conflict", frozenset({"SYN-1004"})),
    ("suspicious authentication challenges appeared overnight", frozenset({"SYN-1007"})),
    ("after replacing my phone I cannot use the authenticator", frozenset({"SYN-1005"})),
    ("the API sends a burst of 429 rate-limit responses", frozenset({"SYN-1006"})),
    ("package tracking has not updated since shipment", frozenset({"SYN-1009"})),
)

# These were reported before this benchmark revision, so they are not holdout data.
REPORTED_CHALLENGES: tuple[tuple[str, frozenset[str]], ...] = (
    ("hitting throttling on our REST calls", frozenset({"SYN-1006"})),
    ("login fails", frozenset({"SYN-1001", "SYN-1005", "SYN-1008"})),
    ("customer cannot access subscription portal", frozenset()),
    ("slow dashboard performance", frozenset()),
    ("billed two times", frozenset({"SYN-1003"})),
)

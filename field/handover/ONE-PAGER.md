# DocMind: one page for the office manager

DocMind answers questions about the files on the shared drive. It names the file and the page for each answer.

## Sign in

1. Open the address of the app. Write it here: ____________________
2. Click "Sign in with Harbor Ridge SSO".
3. Type your user name and password.
4. Type your question in plain words. Click send.
5. When you are done, click "Sign out".

You get your user name and password from the person who runs the server. If you forget the password, ask that person to set a new one.

## What each person can see

| Your group | You can ask about |
| --- | --- |
| Managers | Everything: executive, finance, vendors, leases, maintenance and policies |
| Leasing | Leases and policies |
| Maintenance | Maintenance files and policies |

DocMind will not use a file that your group may not read. It does not tell you that such a file exists.

## Check every answer

Each answer names a file and a page. Open that page and read it. In the test with made-up files, 18 of 20 questions that had an answer got the right answer. 2 did not. The app can be wrong.

## What a refusal means

Sometimes the app says:

> I could not find an answer in the documents you have access to.

This means one of three things:

- The answer is not in any file.
- The answer is in a file that your group may not read.
- The answer is in a file that the app did not find.

The app does not say which one. This is on purpose. It keeps hidden files hidden.

What to do:

1. Ask again with the words that the document would use. Name the file or the thing, for example "the pet policy".
2. If you still get a refusal, ask a manager to look in the file.

## The health check, `field-doctor`

Once a week, and after any restart, run the health check. The command is in `RUNBOOK.md`, in the section "The health check".

It prints 6 lines. Each line starts with `PASS` or `FAIL`.

| Line | Plain meaning |
| --- | --- |
| `keycloak_oidc` | The sign-in service is up. |
| `chromadb` | The file index is up and has files in it. |
| `model_host` | The computer that writes the answers is up and has its model. |
| `ingest_age` | The files were loaded in the last 30 days. |
| `acl_smoke_deny` | A test user could not read a manager-only file. |
| `disk_free` | The server disk has room. |

The last line says `all checks passed`, or says how many checks failed.

## When to call for help

Call the person who runs the server when:

- Any line says `FAIL`, and a second run a few minutes later says `FAIL` again.
- The line `acl_smoke_deny` says `FAIL`. Call at once. Do not let staff use the app until you hear back.
- Someone sees a file name or an answer from a folder that their group may not read. Call at once.
- Staff cannot sign in.
- The health check does not run, or prints an error you do not know.

When you call, say the time and read out the lines that say `FAIL`. Do not read out a password.

Who to call: ____________________

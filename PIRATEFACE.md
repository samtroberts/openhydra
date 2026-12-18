# OpenHydra and Pirate Face

[OpenHydra](https://openhydra.co) lets people share AI models running on their own computers, and use
models others share, over a peer-to-peer network. [Pirate Face](https://pirateface.co) keeps open
model files alive as torrents. The OpenHydra desktop app uses Pirate Face to find and download
models, and works with it in four smaller ways for models you already have. All of it starts with
something you do, and none of it happens in a private deployment.

## What it does

### Find and download a model (Models › Discover)

Before you type, the tab lists the models people download most from Hugging Face, so it isn't
empty. One search looks on Hugging Face and on Pirate Face; each has its own switch. For a model you open,
the app shows its versions, their sizes, whether they fit your computer, and how many people are
sharing it on Pirate Face. You can then:

- **Download** it in the app. The first time, the app asks to set up Pirate Face's own tool, `pf`, in
  OpenHydra's folder. It is a torrent program. When Pirate Face has exactly that version and the tool
  can take it from the people sharing it (today: versions made of several files), it does, and while
  it downloads it also sends pieces to others. "Share pieces while it downloads" is on unless you
  switch it off; then, and for every other version, the files come from Hugging Face only and Pirate
  Face isn't asked.
- **Open it in your torrent app**, or copy its magnet link.

After a download OpenHydra compares **every file** with what Hugging Face publishes for that version.
Files that differ are removed, and only a version whose files all match is offered to your engines.
Models that Hugging Face doesn't list, and models whose licence must be accepted there first, can't
be checked this way: the app doesn't download them, and says so before you use a torrent app.

A downloaded model is never shared by itself: you choose that.

### 1. Look a model up on Pirate Face

In **Models › a model's details**, for a model on your computer, press **Look it up on Pirate Face**.

The app sends the SHA-256 fingerprints it already knows for that model's files to Pirate Face and
shows:

- whether Pirate Face lists the files, and under which repositories (one file is often listed under
  several, when people re-upload it);
- which of those is the repository your model came from;
- how many people seed it and how many are downloading it;
- a link to the model's page on Pirate Face;
- when a model's licence has to be accepted on Pirate Face before it gives out the download, a note
  saying so, with the link. The app never accepts terms for you.

If the app hasn't worked out the fingerprints yet, it says so instead of sending anything.

### 2. "Published file, by Pirate Face's record"

In the same place, press **Check with Pirate Face**. The app reads your copy of the model's file
itself, works out its SHA-256 fingerprint, and asks Pirate Face where that fingerprint is listed.

- If it is listed under the repository your model came from, the app says **Published file, by
  Pirate Face's record**.
- If it is listed only under other repositories, the app says exactly that, and names them.
- If it isn't listed, the app says so; that says nothing for or against the file.

This is useful when the publisher's own page has gone away or can't be reached: Pirate Face keeps its
own record of what was published. It is separate from the app's ordinary "Matches the published file"
check, which asks the publisher itself.

### 3. Seed it on Pirate Face

For a model on your computer that came from a Hugging Face repository, Model details has **Seed it
on Pirate Face** (not when the app only guessed the repository from a folder name). It shows the exact command to run in a terminal, ready to copy:

```
uvx -p 3.13 --from pirateface@latest pf seed <org>/<repo>
```

Seeding means your computer sends the model's files to other people who download it through Pirate
Face, so it stays available. Pirate Face's own tool does the seeding when you run this command
yourself; OpenHydra doesn't seed and never sees your Pirate Face key. The tool needs:

- [uv](https://docs.astral.sh/uv/), which runs Pirate Face's tool;
- a Pirate Face account key (the tool asks for it);
- Transmission or qBittorrent running, with remote control turned on.

Two things to know first: other people downloading the model see your computer's IP address, and
seeding uses your upload bandwidth. Before it seeds, the tool uses the model's files if they are in
the Hugging Face download cache, and otherwise has your torrent program download what is missing,
which can be many gigabytes. If Pirate Face doesn't list the model yet, the tool downloads it from
Hugging Face and submits it to Pirate Face first.

### 4. Run it yourself

When a card someone sent you, or a model shared on the network, states that it came from a Hugging
Face repository, the app shows how to get the model from that repository. The repository is what the
card's maker (or the sharer) states; nobody has checked it.

```
uvx -p 3.13 --from pirateface@latest pf download <org>/<repo>
```

Most models need no account; for some, the licence must first be accepted on Pirate Face or Hugging
Face. Pirate Face's tool downloads every file in the repository, not only the ones in Pirate Face's
torrent (add `--file <name>` for one file). It tries other people's computers first for the files
Pirate Face has (but not, today, when the torrent holds a single file), and gets the others, and any
file that stops arriving for a minute, from Hugging Face. While it downloads it also sends pieces to other downloaders, who see your IP address. With
`--no-upload` it sends nothing, but then it can't use the swarm: files wait a minute, then come from
Hugging Face. Then load the model in an engine on your computer and share it: OpenHydra shows where it came from and can
check its file. If the card states a weights fingerprint, you can compare it with your own copy's
fingerprint in Model details once it is downloaded: if they differ, it isn't the same file.

### If Pirate Face's tool says it "could not reach" pirateface.co

On some Macs, `pf` stops with `error: could not reach https://pirateface.co` although the site is up
(and `pf download` quietly takes every file from Hugging Face, each marked "not in the cached
index"). The cause we found: `uvx -p 3.13` picked a Python 3.13 from python.org whose list of trusted
certificates was never installed, so the tool's secure connection check fails and it reports that as
"could not reach". It depends on which Python `uvx` finds, so not every Mac has it.

- For one command, put the system's certificate list in front of it:
  `SSL_CERT_FILE=/etc/ssl/cert.pem uvx -p 3.13 --from pirateface@latest pf seed <org>/<repo>`
- To fix it for good, run that Python's "Install Certificates" step: open
  `/Applications/Python 3.13/Install Certificates.command`.

The app shows a one-line version of this under each command on a Mac.

## What leaves your computer, and when

| When | What is sent | To |
|---|---|---|
| You open **Models › Discover** with nothing typed, and Hugging Face switched on there (at most once an hour, and once after each start; never when the app starts, never in a private deployment) | A request for Hugging Face's most downloaded models: no search words, no account. Then the names of the models listed, to read their sizes | huggingface.co only; it sees your IP address |
| You type in **Models › Discover** (about half a second after you stop, or when you press Enter) | Your search words; then the names of the models found, at most 40 a search, to read their sizes | huggingface.co and pirateface.co, each only with its switch on; names for sizes only to huggingface.co |
| You open a model there, press **Check**, or open or copy its magnet link | That model's name | pirateface.co; huggingface.co for its list of files |
| You set up the download tool (once) | Nothing about you: it fetches uv, Python and the tool, each checked against a fixed fingerprint or a fixed list | github.com, releases.astral.sh, pypi.org, files.pythonhosted.org |
| You press **Download** | The model's name and the files wanted | huggingface.co |
| …and the version comes from the people sharing it, with "Share pieces" on | Also: your IP address and which torrent you want, and pieces of that model while it downloads. The tool asks your router to open a port for it (NAT-PMP; the tool has no switch for that) | pirateface.co, the people sharing or downloading that model, and computers on BitTorrent's public network (DHT), which help find them |
| You open a model in your own torrent app | Whatever that app sends, your IP address included | Pirate Face's tracker and the people in the torrent |
| You press **Look it up on Pirate Face** | The SHA-256 fingerprints of that model's files (at most 64), then the names of at most three repositories from Pirate Face's own answer, to read how many people seed them | pirateface.co |
| You press **Check with Pirate Face** | The SHA-256 fingerprints of that model's files, as the app read them | pirateface.co |
| Opening a screen, starting the app, showing a command | Nothing, for any of the above | — |

From a lookup or a check, Pirate Face learns that your computer has those files. The app never sends
your name, your email, your questions, file paths or which engine your computer runs, and never uses
your Pirate Face key or Hugging Face account. In a private deployment (OpenHydra's public network
turned off) Discover, downloads and both buttons are off and nothing is sent; the commands to copy
are still shown, because showing a command contacts nothing.

The app's own requests go over https with a time limit and a size limit, and everything that comes
back is checked before it is shown. The same list is in **Settings › Privacy and data**.

Pirate Face is an independent project. OpenHydra is not affiliated with it.

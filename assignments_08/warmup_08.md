# --- Part 1: Warmup — Cloud Concepts ---

# Cloud Concepts Question 1 
1 -> In the cloud, I pay for storage on a pay-as-you-go basis instead of buying my own, so I only pay for what I use. The cloud also scales automatically as demand goes up or down, so I don't have to plan capacity or maintain the hardware.

With my own servers, I pay for the storage upfront. The risk is that if I buy too little, I run out of space, and if I buy too much, I've paid for capacity I don't use.

#  Cloud Concepts Question 2 
2 -> The vertical scaling: Makes one machine bigger (more RAM, CPU, GPU)
The Horizontal : adding more machine and splitting the work accross them.
- Viral web app (1,000 → 100,000 users): Horizontal. Lots of users are all making separate requests, so the work can be shared across many servers. One machine would eventually run out of room, and if it broke, the whole app would go down.
- Model training job running too slowly: Vertical. The job needs one stronger machine with a faster GPU and more RAM to run faster.
- Data pipeline (10 → 10,000 files): Horizontal. Each file can be processed on its own, so the files can be split up and run on many machines at the same time.

# Cloud Concepts Question 3
- SaaS:
Gmail, I just log in and use it, and the provider runs everything else.
Snowflake, It's a finished data warehouse service where I load data and write SQL while Snowflake manages the hardware and software. 

-  IaaS: 
Azure Virtual Machines -> I choose the OS, install my software, and handle updates and security.
AWS S3 -> It gives me raw storage infrastructure that I manage through settings and permissions, but I'm not using a finished app.

- PaaS: 
GitHub Codespaces -> It gives me a ready made development environment in the cloud, and I just bring my code.

-BaaS:
Supabase -> It gives me ready-made backend pieces (database, login, file storage, realtime updates) that I connect to through an API.

- IaaS (Infrastructure as a Service) -> The provider gives me basic computing resources like servers, storage, and networking. Example: Azure Virtual Machines. I manage the operating system, software, security updates, my app, and my data. The provider manages the physical hardware.
- PaaS (Platform as a Service) ->  The provider gives me a ready-to-use platform to run my code on. Example: Azure App Service. I manage: my application code and my data. The provider manages the servers, operating system, and scaling.
- SaaS (Software as a Service) ->  The provider gives me a finished app I use directly. Example: Gmail. I manage: just my own account, settings, and content. The provider manages everything else.

# Cloud Concepts Question 4
-> A managed data platform like Databricks or Snowflake is a service that sets up and runs the cloud resources for data work on my behalf. It handles things like creating and scaling compute clusters, organizing storage, security, and software updates, so I can focus on analyzing data or building machine learning models instead of managing infrastructure.

-> Using a cloud provider like AWS or GCP directly means I assemble and manage those pieces myself. I choose the storage, set up the compute, configure the networking and permissions, and connect everything together.

What I gain from a managed platform: 
- Much faster setup, so I can start working on large-scale data processing or machine learning quickly
- Less complexity, since the platform handles the infrastructure and scaling
- Built-in features like collaboration tools, governance, and optimized performance

What I give up:
- Flexibility, because I can only configure what the platform allows
- Cost, since I pay extra for the convenience, so it can be more expensive than building it myself
- Portability, because relying on one vendor's tools can make it harder to switch later

# Cloud Concepts Question 5
-> The cloud is probably not the right choice when my dataset fits comfortably on a single machine and I don't need massive compute. In that case, processing locally is often faster and cheaper, and it's usually the best way to build an initial prototype. The cloud has a steep learning curve and costs can add up quickly, so it only makes sense once my needs outgrow what one machine can handle.

# --- Part 2: Warmup — Cloud Landscape ---

# Cloud Landscape Question 1
-> The hyper scles: 
1: Amazon Web Services (AWS) -> Its primary strength is having the broadest catalog of services of any provider, which makes it popular with startups, large enterprises, and nonprofits with engineering staff.
2: Google Cloud Platform (GCP) -> Its primary strength is data analytics and machine learning, which makes it a common choice for organizations doing large scale analytics or ML work, such as data heavy tech companies and research teams.
3: Microsoft Azure -> Its primary strength is its tight integration with Microsoft products and enterprise tools, which makes it popular with large companies that already rely on Microsoft software.

# Cloud Landscape Question 2
- > They moved from Microsoft Azure to Supabase for three practical reasons:
1 : Access - Azure needs an organization to set up accounts for you, while Supabase is self-provisioned, quick to start, and has a free tier that covers everything in the course.
2: Pedagogical fit - Azure Blob Storage keeps data as opaque files organized by path, while Supabase stores data as rows and columns in a relational database, which teaches querying and filtering structured data, a skill I'll use in almost every data role
3: Pipeline Coherence - Each pipeline stage is easy to inspect and debug, because I can query either table at any point to check what's in it.

Reflection: This suggests that I shouldn't pick a tool just because it's the biggest or most popular. When starting a new project, I should think about: 
- How easy is the setup? Does it need approval from an organization, and does it have a free tier?
- Does it help me learn and practice skills I will actually use? 
- Is it easy to inspect and debug?
- What does it cost, and is it feasible for my budget, time, and skill level?

# Cloud Landscape Question 3
Object storage:
- AWS S3 - You need to store 10 TB of image files and retrieve them by filename from any machine.

GPU compute (virtual machine):
- AWS EC2 GPU instance - You need to run an ML training job on a GPU for four hours, then shut it down.

Serverless compute:
- AWS Lambda - You need to host a web API that automatically scales up when traffic spikes and scales down when it quiets.

LLM API:
- Anthropic Claude API - You need to send structured data to a large language model and get a text response back.

# Cloud Landscape Question 4
Project: A translator app where someone types text, gets a translation back, and I save every request so I can see which languages people use most.

Stack:
- Anthropic Claude API (LLM API): translates the text.
- AWS Lambda (serverless compute): runs my app and handles more or fewer users automatically.
- Supabase (relational database): saves each request in a table that I can search with SQL.

Benefit of using one provider:
It's simpler. I would have one account, one bill, and services that already work well together, so there's less to learn and fix.

What I would give up:
- I might not get the best tool for each job.
- It would be harder to switch to another provider later.
- If that provider goes down, my whole project goes down.
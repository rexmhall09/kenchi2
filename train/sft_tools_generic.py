"""Generic tool-use episode generator (an environment: every tool, schema, request and result is simulated).

    python -m train.sft_tools_generic --out tools-generic --model path/to/model-or-tokenizer
        [--direct-file direct.jsonl] [--train 2000] [--seed 126042]     (--train: 2000 or more)

Writes train.jsonl, heldout.jsonl (unseen tool concepts + seen concepts with new arguments), stats.json and
SAMPLES.md under --out. --model is a checkpoint folder or tokenizer.model; it is only used to check that every
target round-trips through the chat codec.

--direct-file (optional) is a JSONL of your own plain two-turn chat episodes, the same format sft_data writes
({"id", "family", "split", "messages": [user, assistant]}); they are replayed with tools offered but not needed,
so the model learns not to call a tool when it can just answer. Without it the 'direct' share goes to 'single'.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator
from kenchi2.codec import compact_tool_call, tools_text
from serve import codec_for
from train import sft_harness as harness
from train.sft_data import A, CALL, TOOL, U, load_templates

OUT = Path("tools-generic")
MODEL = None
MIX = dict(single=50, chain=10, followup=10, clarify=8, error=4, direct=10, competition=8)
BANNED = re.compile(r"\b(?:don['’]?t know|not sure|can['’]?t (?:find|tell)|unable|i['’]?m sorry|as an ai|i (?:cannot|can['’]?t) (?:help|do that)|no idea)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)")
T = load_templates()

# Each line specifies a domain, the lookup subject, identifier prefix (or 'city'),
# and independently simulated domain operations. Ranges include their display units.
# Synonyms are also used in the requests independently of the schema description.
CATALOG = """
weather|city|city|temperature~air temperature=-8:38:°C;dew point~dew-point temperature=-12:24:°C;wind speed~surface wind speed=1:65:km/h;visibility~viewing distance=1:25:km;relative humidity~humidity=15:99:%;cloud cover~cloud coverage=0:100:%;air pressure~barometric pressure=980:1030:hPa;rainfall~measured precipitation=0:49:mm;sunrise~sunrise time=dawn;sunset~sunset time=dusk;UV index~ultraviolet index=0:11;wind direction~prevailing wind direction=north/east/southwest/northwest
timers|timer|TM|remaining time~time left=1:110:minutes;elapsed time~time elapsed=1:90:minutes;repeat interval~time between repeats=3:180:minutes;alarm sound~alert tone=marimba/chimes/bell;countdown length~original duration=2:120:minutes;repeat count~number of repeats=1:12;timer state~countdown status=running/paused/finished
calendar|event|EV|start time~scheduled start=clock;end time~scheduled finish=clock;venue~meeting place=Maple Hall/Studio West/Room B;guest count~number of invitees=2:35;organizer~event host=person;RSVP deadline~response deadline=date;recurrence~repeat schedule=weekly/monthly/daily;meeting duration~length of the meeting=15:180:minutes;attendance limit~maximum attendance=10:140
reminders|reminder|RM|due date~trigger date=date;notification time~alert time=clock;snooze length~snooze interval=2:45:minutes;delivery channel~notification channel=email/push/SMS;priority~urgency=low/normal/high;repeat rule~reminder frequency=daily/weekly/monthly;reminder status~completion state=pending/completed/snoozed
mail|email thread|EM|subject line~email subject=Schedule change/Updated menu/Friday agenda;unread count~unread messages=0:17;attachment count~number of attachments=0:12;sender~original sender=person;message count~thread length=1:45;last reply date~most recent response date=date;mailbox~mail folder=Inbox/Receipts/Projects;largest attachment size~size of the largest attachment=1:25:MB
contacts|contact|CT|work number~office phone=phone;email address~email=email;employer~company=North Mill/Arc Studio/Cedar Press;department~team=Editorial/Operations/Engineering;preferred nickname~nickname=Jules/Kit/Rae;birthday~birth date=birthday;postal code~ZIP code=zip;contact method~preferred way to get in touch=text/email/phone
files|file|FL|byte size~length in bytes=20:94000:bytes;extension~filename extension=.pdf/.txt/.csv;owner~file owner=person;creation date~date created=date;last modified date~date last edited=date;line count~number of lines=3:1800;permissions~access mode=read-only/read-write;parent directory~containing folder=projects/notes/reports;encoding~character encoding=UTF-8/UTF-16/ASCII
notes|notebook|NB|note count~number of notes=0:380;pinned count~number of pinned notes=0:15;cover color~cover colour=teal/plum/olive;most recent title~latest note title=Packing list/Meeting notes/Garden plan;collaborator count~number of collaborators=1:12;default tag~default note label=work/home/ideas;last sync time~most recent sync=clock
media|album|AL|track count~number of tracks=4:22;running time~album length=18:91:minutes;release year~year of release=1967:2025;record label~music label=Blue Pier/Sundial Records/Field Sound;genre~musical genre=jazz/folk/ambient;lead artist~credited artist=person;disc count~number of discs=1:4;recording studio~studio name=Stone Room/Loft Two/Oak Sound
home|room|HM|thermostat setpoint~target temperature=16:27:°C;light level~brightness setting=0:100:%;occupancy~occupancy status=occupied/empty;window state~window position=open/closed;fan speed~ceiling fan setting=low/medium/high;blind position~shade position=0:100:%;active scene~current lighting scene=reading/dinner/evening;outlet power~outlet consumption=2:1600:W
orders|order|OD|order total~total charged=5:950:USD;payment state~payment status=paid/pending/refunded;item count~number of items=1:22;discount~discount amount=1:30:USD;fulfillment state~order status=processing/packed/shipped;return deadline~last return date=date;delivery fee~shipping cost=0:25:USD;invoice number~billing reference=code
shipping|parcel|PK|last checkpoint~last tracking location=Union Depot/East Terminal/South Hub;package weight~shipment weight=1:24:kg;estimated arrival~expected delivery date=date;carrier~delivery company=Fleet Post/Swift Parcel/Harbor Express;delivery window~scheduled delivery window=9 AM to noon/2 PM to 5 PM;signature requirement~signature policy=required/optional;service class~delivery tier=standard/express/overnight;delivery attempts~number of attempts=0:4
transit|route|RT|fare~single fare=1:14:USD;stop count~number of stops=3:55;first departure~first service=early;last departure~last service=dusk;headway~time between departures=3:45:minutes;travel time~journey duration=5:120:minutes;terminus~final stop=Hill Square/West Quay/Meadow Park;service alerts~number of active disruptions=0:6
flights|flight|FT|departure gate~boarding gate=gate;boarding time~scheduled boarding=clock;baggage carousel~baggage belt=1:14;departure delay~delay at departure=0:110:minutes;aircraft type~plane model=A320/E190/B787;arrival terminal~destination terminal=A/B/C;cruising altitude~planned cruise altitude=30000:39000:ft;flight duration~time in the air=35:600:minutes
hotels|hotel|HT|check-in time~earliest check-in=afternoon;checkout time~latest checkout=morning;nightly rate~room rate=65:350:USD;parking fee~daily parking rate=5:40:USD;pool hours~swimming hours=7 AM to 8 PM/8 AM to 7 PM;vacancy count~available rooms=0:35;breakfast price~cost of breakfast=5:28:USD;pet policy~rules for pets=dogs only/pets welcome/no pets
finance|account|AC|available balance~spendable balance=12:9500:USD;pending charges~pending charge total=1:500:USD;transfer limit~daily transfer cap=250:9000:USD;interest rate~annual interest rate=1:9:%;statement date~last statement date=date;maintenance fee~monthly account fee=0:20:USD;overdraft limit~overdraft allowance=0:800:USD
stocks|security|ST|closing price~last close=4:920:USD;trading volume~volume traded=8000:940000:shares;dividend yield~annual yield=1:9:%;exchange~listing venue=NASDAQ/NYSE/LSE;market sector~industry sector=energy/utilities/technology;opening price~session open=4:920:USD;daily high~session high=4:980:USD;earnings date~next earnings date=date
dictionary|entry|WD|part of speech~word class=noun/verb/adjective;syllable count~number of syllables=1:6;language of origin~source language=Latin/Greek/French;usage register~level of formality=formal/informal/neutral;first attestation~earliest recorded year=1350:1920;sense count~number of meanings=1:8;stress position~primary stress=first syllable/second syllable
database|table|DB|row count~number of records=10:25000;primary key~primary key column=record_id/item_id/event_id;column count~number of columns=2:35;index count~number of indexes=0:12;storage size~disk usage=1:400:MB;replication lag~replica delay=0:45:seconds;last backup date~latest backup=date;storage engine~database engine=InnoDB/MyISAM/RocksDB
support|ticket|TK|assignee~assigned agent=person;queue~support queue=billing/onboarding/returns;escalation level~support tier=1:4;response deadline~reply deadline=clock;ticket status~resolution state=open/pending/resolved;reopen count~times reopened=0:8;customer rating~satisfaction score=1:5;first response time~time to first reply=2:95:minutes
servers|server|SV|CPU load~CPU utilization=1:99:%;free memory~available RAM=1:256:GB;uptime~time since boot=1:950:hours;kernel version~kernel release=6.1.4/6.6.8/5.15.0;disk capacity~total disk space=16:3000:GB;packet loss~lost packet percentage=0:12:%;region~hosting region=us-west/eu-central/ap-south;open connections~active connections=1:1400
fitness|workout|WK|step count~total steps=300:18000;distance~distance covered=1:42:km;active time~moving time=5:160:minutes;average heart rate~mean heart rate=75:170:bpm;elevation gain~total ascent=2:1300:m;cadence~mean cadence=70:180:steps/min;energy burned~estimated energy used=30:1300:kcal;workout type~activity type=walking/cycling/running
recipes|recipe|RC|baking temperature~oven temperature=150:230:°C;prep time~preparation time=3:60:minutes;serving count~number of servings=2:15;cook time~cooking time=5:150:minutes;main ingredient~principal ingredient=chickpeas/potatoes/mushrooms;rest time~resting time=2:40:minutes;difficulty~skill level=easy/moderate/advanced;pan size~pan diameter=18:32:cm
sports|match|MT|home score~home team score=0:8;away score~away team score=0:8;referee~match official=person;attendance~spectator count=200:45000;kickoff time~scheduled kickoff=clock;stadium~match venue=West Oval/City Ground/Pine Field;added time~stoppage time=1:9:minutes;yellow cards~caution count=0:9
games|game session|GS|round number~current round=1:25;leader~current leader=person;player count~number of players=2:10;turn limit~time per turn=15:120:seconds;high score~top score=20:9500;deck size~remaining cards=1:52;game mode~play mode=classic/cooperative/tournament
inventory|product|SK|on-hand quantity~stock on hand=0:900:units;reorder point~reorder threshold=2:110:units;bin location~storage bin=bin;wholesale price~unit wholesale cost=2:300:USD;lead time~replenishment time=1:35:days;reserved quantity~units on hold=0:20:units;case size~units per case=2:48:units
payroll|payslip|PS|gross pay~earnings before deductions=500:4900:USD;net pay~take-home pay=400:4000:USD;tax withheld~withholding amount=50:750:USD;pay date~payment date=date;overtime hours~hours of overtime=1:18:hours;leave balance~remaining paid leave=1:190:hours;pay frequency~pay schedule=weekly/biweekly/monthly
sensors|sensor|SN|battery level~remaining battery=0:100:%;sample interval~sampling period=1:120:seconds;signal strength~received signal strength=-95:-30:dBm;firmware version~firmware release=2.4.1/3.0.2/1.8.5;last calibration~calibration date=date;fault count~number of faults=0:15;reporting mode~transmission mode=periodic/on change
printing|print job|PJ|page count~number of pages=1:90;paper size~sheet size=A4/A3/Letter;copy count~number of copies=1:25;ink mode~color mode=color/grayscale;queue position~place in the print queue=1:24;duplex mode~sides setting=single-sided/double-sided;print resolution~output resolution=300:1200:dpi
cinema|screening|MV|subtitle language~caption language=Spanish/French/English;trailer time~time for trailers=3:25:minutes;screen number~auditorium number=1:20;projection format~screening format=IMAX/35 mm/digital;remaining tickets~unsold tickets=0:180;film rating~age rating=PG/PG-13/G;doors opening time~doors time=clock
gardens|planting bed|GB|soil pH~soil acidity=5:8;mulch depth~mulch thickness=1:9:cm;last watering date~most recent watering=date;soil moisture~soil water content=12:70:%;irrigation time~irrigation duration=5:60:minutes;sun exposure~light exposure=full sun/partial shade/full shade;soil texture~soil type=loam/clay/sandy loam;bed area~planted area=2:80:m²;planted variety~cultivar=Blue Lake/Ruby Queen/Golden Acre;frost cover~frost protection=fleece/cloche/none
libraries|library item|LB|call number~shelf mark=code;loan period~borrowing period=3:42:days;renewals left~remaining renewals=0:4;hold queue length~number of waiting patrons=0:26;edition~edition number=1:12;binding~binding type=paperback/hardcover/spiral;collection~shelving collection=reference/local history/fiction;checkout count~times borrowed=1:790;overdue fine~daily overdue fee=1:5:USD;loan status~circulation status=available/on loan/on hold
kilns|firing program|KN|peak temperature~top firing temperature=900:1290:°C;soak time~hold at peak=5:90:minutes;ramp rate~heating rate=45:180:°C/hour;cone rating~target cone=4:10;cooling rate~programmed cooldown rate=20:150:°C/hour;firing atmosphere~kiln atmosphere=oxidation/reduction;clay body~recommended clay=porcelain/stoneware;preheat duration~candling time=1:12:hours;segment count~number of firing stages=2:11;vent setting~exhaust setting=open/closed
hiking|trail|TR|trail length~path length=2:48:km;highest point~peak elevation=400:3400:m;blaze color~trail marker color=blue/yellow/red;water crossings~number of stream crossings=0:12;trail surface~path surface=gravel/bedrock/packed dirt;route shape~course type=loop/out and back/point to point;permit fee~hiking permit cost=2:32:USD;estimated hiking time~suggested walking time=1:10:hours;switchback count~number of switchbacks=0:38;steepest grade~maximum slope=2:30:%
laundry|wash cycle|LC|spin speed~final spin setting=400:1400:rpm;wash temperature~wash water temperature=20:90:°C;rinse count~number of rinses=1:5;load capacity~maximum laundry weight=2:13:kg;detergent dose~detergent volume=15:90:mL;drum action~agitation setting=gentle/normal/vigorous;cycle length~wash duration=20:150:minutes;water use~water per load=25:90:L;drying mode~dryer setting=air dry/low heat/high heat;fabric setting~fabric program=cotton/wool/synthetics
astronomy|observing session|AS|target constellation~planned constellation=Orion/Cygnus/Lyra;eyepiece focal length~eyepiece size=5:40:mm;exposure length~single exposure time=2:180:seconds;filter band~optical filter=red/blue/green;frame count~number of exposures=3:180;lunar illumination~illuminated moon fraction=0:100:%;aperture~telescope diameter=60:500:mm;seeing~atmospheric seeing=1:5:arcseconds;tracking mode~mount tracking rate=sidereal/lunar/solar;sky brightness~sky background=18:22:mag/arcsec²
"""
HELD = {'gardens','libraries','kilns','hiking','laundry','astronomy'}

# Two request constructions per action, separately varied from the function documentation.
# Parameters are introduced in order, and the last field defines the simulated result.
ACTIONS = """
weather|current conditions|city|Get the current weather in {a}.|What's it like outside in {a}?|weather
timers|start countdown|minutes|Set a timer for {a} minutes.|Start a {a}-minute countdown.|Timer set for {a} minutes
timers|pause timer|ref|Pause timer {a}.|Put timer {a} on hold.|Timer {a} paused
timers|resume timer|ref|Resume timer {a}.|Get timer {a} running again.|Timer {a} resumed
timers|rename timer|ref,title|Rename timer {a} to {b}.|Call timer {a} “{b}”.|Timer {a} renamed to {b}
calendar|reschedule event|ref,date|Move event {a} to {b}.|Reschedule event {a} for {b}.|Event {a} moved to {b}
calendar|invite guests|ref,people|Invite {b} to event {a}.|Add {b} to the guest list for event {a}.|Invitations sent to {b}
calendar|create event|title,date|Schedule {a} for {b}.|Put {a} on my calendar for {b}.|{a} scheduled for {b}
reminders|create reminder|task,date|Remind me to {a} on {b}.|Set a reminder for {b} to {a}.|Reminder set for {b}
reminders|snooze reminder|ref,minutes|Snooze reminder {a} for {b} minutes.|Put off reminder {a} by {b} minutes.|Reminder {a} snoozed for {b} minutes
mail|send email|email,body|Email {a} saying “{b}”.|Send “{b}” by email to {a}.|Email sent to {a}
mail|mark unread|ref|Mark email thread {a} unread.|Put {a} back in my unread mail.|Thread {a} marked unread
mail|move thread|ref,folder|Move email thread {a} into {b}.|File the conversation {a} under {b}.|Thread {a} moved to {b}
contacts|send text|person,body|Text {a} “{b}”.|Send {a} the message “{b}”.|Message sent to {a}
contacts|update email|ref,email|Change the email for contact {a} to {b}.|Set {b} as the email address for contact {a}.|Email updated to {b}
contacts|set nickname|ref,title|Give contact {a} the nickname {b}.|Set the nickname on contact {a} to {b}.|Nickname changed to {b}
files|read file|path|Read {a} for me.|What's in {a}?|filetext
files|move file|path,folder|Move {a} into {b}.|Put the file {a} in the {b} folder.|File moved to {b}
files|make folder|folder|Create a folder named {a}.|Make a new directory called {a}.|Folder {a} created
files|count lines|path|Count the lines in {a}.|How many lines does {a} contain?|countlines
notes|add task|task|Add “{a}” to my to-do list.|Put “{a}” on my task list.|Task added: {a}
notes|label note|ref,tags|Tag note {a} with {b}.|Apply the labels {b} to note {a}.|Labels applied: {b}
notes|pin notebook|ref|Pin notebook {a}.|Keep notebook {a} pinned at the top.|Notebook {a} pinned
media|play album|title|Play the album {a}.|Put on the album called {a}.|Now playing {a}
media|set volume|percent|Set playback volume to {a} percent.|Change the player volume to {a} percent.|Volume set to {a}%
media|seek track|seconds|Jump to {a} seconds in the song.|Seek to the {a}-second mark.|Playback moved to {a} seconds
media|set repeat|repeat|Set playback repeat to {a}.|Choose {a} as the repeat mode.|Repeat mode set to {a}
home|switch lights|room,enabled|Turn the lights {b} in the {a}.|Switch the {a} lights {b}.|Lights switched {b} in the {a}
home|set thermostat|room,temp|Set the {a} thermostat to {b} °C.|Make the thermostat in the {a} read {b} °C.|Thermostat set to {b} °C in the {a}
home|dim lights|room,percent|Dim the lights in the {a} to {b} percent.|Set {a} lighting to {b} percent brightness.|Brightness set to {b}% in the {a}
home|position blinds|room,percent|Open the {a} blinds to {b} percent.|Set the blinds in the {a} to {b} percent open.|Blinds set to {b}% in the {a}
orders|cancel order|ref|Cancel order {a}.|Call off order {a}.|Order {a} canceled
orders|set gift note|ref,body|Put “{b}” on the gift note for order {a}.|Use “{b}” as the gift message on order {a}.|Gift message saved for order {a}
shipping|hold parcel|ref,date|Hold parcel {a} until {b}.|Keep parcel {a} at the depot until {b}.|Parcel {a} held until {b}
shipping|change delivery address|ref,address|Redirect parcel {a} to {b}.|Change the delivery address on parcel {a} to {b}.|Parcel redirected to {b}
transit|find local time|city|What time is it in {a}?|Give me the local time in {a}.|time
transit|plan journey|city,othercity|Find a route from {a} to {b}.|How can I get from {a} to {b}?|route
flights|select seat|ref,seat|Reserve seat {b} on flight {a}.|Put me in seat {b} for flight {a}.|Seat {b} reserved on flight {a}
hotels|request checkout|ref,hour|Request a {b} checkout at hotel {a}.|Ask hotel {a} for checkout at {b}.|Checkout requested for {b}
finance|convert currency|amount,currency,othercurrency|Convert {a} {b} to {c}.|What is {a} {b} worth in {c}?|exchange
finance|convert length|length,unit,otherunit|Convert {a} {b} to {c}.|How many {c} are there in {a} {b}?|convert
stocks|set price alert|ticker,amount|Alert me if {a} rises above {b} USD.|Notify me when {a} trades higher than {b} USD.|Alert set above {b} USD for {a}
stocks|get stock quote|ticker|What's the share price of {a}?|Quote me the latest price for {a}.|price
dictionary|translate phrase|phrase,language|Translate “{a}” into {b}.|How do you say “{a}” in {b}?|translate
dictionary|uppercase text|body|Put “{a}” in uppercase.|Capitalize every letter in “{a}”.|upper
dictionary|count words|body|Count the words in “{a}”.|How many words are in “{a}”?|words
database|name table|ref,title|Rename table {a} to {b}.|Set the name of table {a} to {b}.|Table renamed to {b}
support|assign ticket|ref,person|Assign ticket {a} to {b}.|Make {b} responsible for ticket {a}.|Ticket {a} assigned to {b}
support|change priority|ref,priority|Set ticket {a} to {b} priority.|Change the priority on ticket {a} to {b}.|Priority changed to {b}
servers|set backup time|ref,hour|Schedule backups for server {a} at {b}.|Set {b} as the backup time on server {a}.|Backups scheduled for {b}
fitness|log distance|length|Log a run of {a} km.|Record {a} km of running.|Run logged: {a} km
fitness|log steps|steps|Log {a} steps for today.|Put down {a} steps in my activity log.|Logged {a} steps
recipes|scale servings|ref,quantity|Scale recipe {a} to {b} servings.|Adjust recipe {a} to feed {b} people.|Recipe scaled to {b} servings
sports|record score|ref,score|Set the score for match {a} to {b}.|Record {b} as the score for match {a}.|Score recorded: {b}
games|roll die|sides|Roll a {a}-sided die.|Give me one roll of a die with {a} sides.|roll
games|draw cards|quantity|Draw {a} cards from the deck.|Deal me {a} cards.|cards
inventory|reserve units|ref,quantity|Reserve {b} units of product {a}.|Set aside {b} units of product {a}.|Reserved {b} units of product {a}
inventory|set reorder point|ref,quantity|Change the reorder point for {a} to {b} units.|Reorder {a} whenever stock falls to {b} units.|Reorder point set to {b} units
payroll|log overtime|ref,length|Add {b} hours of overtime to payslip {a}.|Record {b} overtime hours on payslip {a}.|Recorded {b} hours of overtime
sensors|set sample interval|ref,seconds|Sample sensor {a} every {b} seconds.|Change sensor {a} to one sample per {b} seconds.|Sampling interval set to {b} seconds
printing|submit print job|path,quantity|Print {b} copies of {a}.|Send {a} to the printer for {b} copies.|Queued {b} copies of {a}
cinema|reserve tickets|ref,quantity|Reserve {b} tickets to screening {a}.|Hold {b} seats for screening {a}.|Reserved {b} tickets for screening {a}
gardens|water planting bed|ref,liters|Water planting bed {a} with {b} liters.|Give planting bed {a} {b} liters of water.|Delivered {b} liters to planting bed {a}
libraries|renew loan|ref|Renew my loan for item {a}.|Extend the loan on library item {a}.|Loan renewed for {a}
kilns|schedule firing|ref,hour|Start firing program {a} at {b}.|Schedule kiln program {a} for {b}.|Firing scheduled for {b}
hiking|save trail waypoint|ref,point|Save a waypoint on trail {a} at {b}.|On trail {a}, mark the coordinates {b}.|Waypoint saved at {b}
laundry|start wash|ref|Start wash cycle {a}.|Run laundry cycle {a} now.|Wash cycle {a} started
astronomy|add exposures|ref,quantity|Add {b} exposures to observing session {a}.|Schedule {b} more frames for observing session {a}.|Added {b} exposures to session {a}
"""
# Input type, schema aliases, and what the parameter actually refers to.
SLOTS = {
 'city':('s','city/location/place','city name'), 'othercity':('s','destination/to_city/arrival_city','destination city'),
 'ref':('s','id/reference/record_id','identifier'), 'label':('s','label/name/title','record label'),
 'minutes':('i','minutes/duration_minutes/duration','duration in minutes'), 'seconds':('i','seconds/offset_seconds/time_seconds','time in seconds'),
 'date':('s','date/day/scheduled_date','calendar date'), 'title':('s','title/new_name/name','title or name'),
 'task':('s','task/item/text','task text'), 'person':('s','person/contact/recipient','person’s name'),
 'people':('array','guests/invitees/names','guest names'), 'tags':('array','tags/labels/categories','labels to apply'),
 'email':('s','email/address/email_address','email address'), 'body':('s','text/body/message','literal text'),
 'room':('s','room/location/area','room name'), 'enabled':('b','on/enabled/power','true for on and false for off'),
 'temp':('n','celsius/temperature/temp_c','temperature in Celsius'), 'amount':('n','amount/value/price','monetary amount'),
 'length':('n','amount/value/quantity','numeric quantity'), 'liters':('n','liters/volume_l/volume','liters of water'),
 'percent':('i','percent/level/percentage','percentage from 0 to 100'), 'steps':('i','steps/count/step_count','number of steps'),
 'sides':('i','sides/faces/side_count','number of die faces'), 'quantity':('i','count/quantity/number','number of items'),
 'path':('s','path/file_path/file','file path'), 'folder':('s','folder/directory/destination','directory name'),
 'address':('address','address/destination/new_address','street and city'), 'seat':('s','seat/seat_number/seat_id','seat assignment'),
 'hour':('s','time/local_time/at','local clock time'), 'currency':('USD EUR CAD GBP JPY','from_currency/source/from_code','source currency'),
 'othercurrency':('USD EUR CAD GBP JPY','to_currency/target/to_code','destination currency'),
 'unit':('m km cm ft','from_unit/source/from_length_unit','source unit'), 'otherunit':('m km cm ft','to_unit/target/to_length_unit','destination unit'),
 'repeat':('off one all','repeat/mode/repeat_mode','repeat mode'), 'priority':('low normal high urgent','priority/level/urgency','priority'),
 'ticker':('s','symbol/ticker/stock','ticker symbol'), 'phrase':('s','phrase/text/source_text','text to translate'),
 'language':('Spanish French German','language/target_language/target','target language'),
 'score':('score','score/result/goals','home and away scores'), 'point':('point','point/coordinates/waypoint','latitude and longitude'),
 'asof':('s','as_of/snapshot_date/on_date','date of the historical snapshot'),
}
CITIES = ('Lisbon Oslo Dublin Milan Kyoto Denver Boston Tunis Riga Bern Paris Rome Accra Lagos Seoul Lima Perth Basel Quito Vienna'.split(),
          'Madrid Nairobi Tallinn Porto Jaipur Busan Cork Turin Ottawa Sendai Graz Split Hobart Genoa Izmir Dakar Brno Breda Wuhan Recife'.split())
FIRST = ('Dana Evan Jules Keira Mira Sam Theo Vera Ada Nico Ellis Ben Jade Lia Ari Luis'.split(),
         'Uma Rosa Fern Hugo Inez Petra Esme Finn Alma Leon Noel Maya Tess Zane Nora Max'.split())
LAST = ('Park Bell Lake Diaz Moss Lane Dean Howe Kim Roy Shaw Bose Wood Ruiz'.split(),
        'Vale Tran Reed Holt Ford Chen Ross Pike Lin Ward Lowe West Grey Dunn'.split())
ADJ = ('North Cedar Silver Maple River Blue Stone Amber Harbor Quiet Pine Meadow Willow Copper'.split(),
       'East Hazel Golden Elm Brook Red Flint Coral Summit Bright Spruce Lake Birch Opal'.split())
NOUN = ('Crossing Beacon Orchard Harbor Market Corner Bridge Field Hill Point House Grove Mill'.split(),
        'Landing Garden Cove Park Ridge Junction Quay Circle Heights Reach Hall Plaza Walk'.split())
def pickname(r, held):
    return r.choice(FIRST[held])+' '+r.choice(LAST[held])

def label(r, held):
    return r.choice(ADJ[held])+' '+r.choice(NOUN[held])

def stable(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:8],'big')

def slug(text):
    return '_'.join(re.findall(r'[a-z0-9]+', text.lower()))

@dataclass(frozen=True)
class Concept:
    domain: str
    op: str
    kind: str
    slots: tuple
    variants: tuple
    result: str

    @property
    def key(self):
        return self.domain + '.' + slug(self.op)

DOM = {}
CONCEPTS = {}
def register(c):
    assert c.key not in CONCEPTS, c
    CONCEPTS[c.key] = c

for line in CATALOG.strip().splitlines():
    domain, subject, prefix, fields = line.split('|')
    DOM[domain] = subject, prefix
    slot = 'city' if prefix == 'city' else 'ref'
    for field in fields.split(';'):
        names, result = field.split('=')
        words = tuple(names.split('~'))
        register(Concept(domain, words[0], 'field',(slot,),words,result))
    if slot == 'ref':
        register(Concept(domain,'find '+subject+' ID','resolve',('label',),(),prefix))
for line in ACTIONS.strip().splitlines():
    domain, op, slots, q1, q2, result = line.split('|')
    register(Concept(domain,op,'action',tuple(slots.split(',')),(q1,q2), result))

EXTRA = """
bicycles|rental bike|BK|frame size~frame height=44:61:cm;gear count~number of gears=1:24;tire pressure~recommended tire pressure=28:100:psi;lock type~bike lock design=U-lock/chain/folding lock;pickup station~collection dock=Union Square/River Street/Market Gate;hourly fee~rental price per hour=1:12:USD;wheel diameter~wheel size=20:29:in;assist level~motor assist setting=eco/tour/sport
podcasts|podcast episode|PC|episode number~installment number=1:260;guest speaker~featured guest=person;season number~show season=1:12;publish date~publication date=date;ad breaks~number of ad breaks=0:6;intro length~opening segment length=5:90:seconds;chapter count~number of chapters=1:15;audio bitrate~stream bitrate=64:320:kbps
sewing|sewing pattern|SW|seam allowance~seam margin=5:20:mm;fabric width~required fabric width=90:160:cm;button count~number of buttons=1:16;zipper length~zip length=8:65:cm;pattern pieces~number of pattern pieces=2:30;ease allowance~wearing ease=1:12:cm;interfacing type~recommended interfacing=woven/knit/nonwoven;fabric length~required fabric length=1:5:m
venues|conference room|CR|seated capacity~seated occupancy limit=4:160;projector resolution~native projector resolution=1080p/720p/4K;whiteboard count~number of whiteboards=0:6;table layout~seating arrangement=classroom/boardroom/theater;microphone count~number of microphones=0:8;hourly rental~room hire per hour=15:110:USD;ceiling height~room height=2:8:m;access time~earliest room access=early
audio|microphone|MC|polar pattern~pickup pattern=cardioid/omnidirectional/figure eight;connector~output connector=XLR/USB-C/TRS;diaphragm size~capsule diameter=10:34:mm;pad setting~attenuation pad=0:20:dB;maximum SPL~maximum sound pressure level=115:145:dB;output impedance~source impedance=40:450:ohms;low cut~high-pass cutoff=40:120:Hz;microphone weight~body weight=75:900:g
aquariums|aquarium|AQ|tank volume~tank capacity=20:500:L;salinity~salt concentration=0:36:ppt;filter flow~filter flow rate=80:1800:L/hour;light period~daily photoperiod=5:14:hours;water hardness~general hardness=2:22:dGH;fish count~number of fish=2:48;water change interval~time between water changes=3:20:days;heater power~heater wattage=25:350:W
textiles|yarn lot|YN|fiber composition~fiber content=wool/cotton/alpaca;yardage~length per skein=60:480:yards;dye lot~dye batch=code;strand count~number of plies=1:8;gauge~stitches per inch=2:10;skein weight~weight per skein=25:200:g;treatment~fiber finish=superwash/untreated/mercerized;colorway~yarn shade=Sea Glass/Brick Dust/Heather
coffee|coffee lot|CF|roast level~roast profile=light/medium/dark;process~processing method=washed/natural/honey;growing elevation~farm elevation=600:2200:m;harvest year~crop year=2021:2026;roast date~date roasted=date;bag size~net bag weight=100:1000:g;cupping score~tasting score=78:95;bean variety~coffee cultivar=Bourbon/Typica/Caturra
camping|campsite|CP|tent limit~maximum tents=1:6;quiet hours~quiet period=10 PM to 7 AM/9 PM to 6 AM;fire rule~campfire policy=fire ring only/no open fires;vehicle limit~maximum vehicles=1:4;hookup type~utility hookup=electric only/full hookup/none;pad length~tent pad length=3:12:m;nightly fee~site fee per night=8:65:USD;water tap distance~distance to water=5:300:m
maps|map sheet|MP|contour interval~contour spacing=2:100:m;projection~map projection=Mercator/Lambert conformal conic;sheet number~sheet index=1:250;survey year~year surveyed=1960:2025;map scale denominator~scale denominator=1000:50000;sheet width~printed map width=20:100:cm;north reference~north convention=true north/grid north;revision date~last map revision=date
"""
for line in EXTRA.strip().splitlines():
    domain, subject, prefix, fields = line.split('|')
    DOM[domain] = subject,prefix
    for field in fields.split(';'):
        names, result = field.split('=')
        words = tuple(names.split('~'))
        register(Concept(domain,words[0],'field',('ref',),words,result))
    register(Concept(domain,'find '+subject+' ID','resolve',('label',),(),prefix))


# Domain-specific requests, each authored for the corresponding operation.
# The last column is either a simulator key (@) or the service confirmation.
EVERYDAY = """
[weather]
rain probability|city,date|Will I need an umbrella in {a} on {b}?|What's the chance of rain in {a} on {b}?|@1:96:%
wind forecast|city,date|How windy will it be in {a} on {b}?|Check the wind forecast for {a} for {b}.|@2:60:km/h
daily high forecast|city,date|How warm will {a} get on {b}?|Give me the forecast high for {a} on {b}.|@2:35:°C
pollen outlook|city|How bad is the pollen in {a}?|Check today's pollen level in {a}.|@low/moderate/high
air quality|city|Is the air clean in {a} today?|What's the air quality reading in {a}?|@good/moderate/unhealthy
[calendar]
block time|task,hour,minutes|Block {c} minutes at {b} to {a}.|Hold {c} minutes on my calendar at {b} for me to {a}.|Blocked {c} minutes at {b}
check availability|person,date|Is {a} free on {b}?|Check whether {a} has any room in their calendar on {b}.|@available/fully booked
find next meeting|person|When am I next meeting {a}?|Look up my next meeting with {a}.|@clock
remove guest|event,person|Take {b} off the invite list for {a}.|Remove {b} from the meeting called {a}.|Removed {b} from {a}
set meeting place|event,room|Move {a} to the {b}.|Use the {b} as the meeting room for {a}.|Meeting moved to the {b}
add agenda item|event,body|Put “{b}” on the agenda for {a}.|Add “{b}” as a discussion item at {a}.|Added the agenda item to {a}
[reminders]
weekday reminder|task,weekday,hour|Every {b} at {c}, remind me to {a}.|Set a weekly reminder to {a} on {b} at {c}.|Reminder scheduled for {b} at {c}
complete reminder|task|Mark my reminder to {a} as done.|I finished the task to {a}. Check off that reminder.|Marked the reminder to {a} complete
change reminder sound|task,tone|Use {b} for my reminder to {a}.|Change the sound on the reminder to {a} to {b}.|Reminder sound changed to {b}
[mail]
save email draft|email,body|Draft an email to {a} that says “{b}”.|Save “{b}” as an unsent email to {a}.|Draft saved for {a}
forward email|subject,email|Forward the email titled “{a}” to {b}.|Send {b} a copy of the email with the subject “{a}”.|Forwarded the email to {b}
find unread mail|person|How many unread emails do I have from {a}?|Count my unread messages from {a}.|@0:35
mute thread|subject|Mute the email thread “{a}”.|Silence notifications for the conversation titled “{a}”.|Muted the thread “{a}”
schedule email|email,body,hour|Email {a} at {c} saying “{b}”.|Schedule “{b}” to go to {a} by email at {c}.|Email scheduled for {c}
[contacts]
contact number|person|What's {a}'s phone number?|Look up the phone number for {a}.|@phone
contact email|person|What email address do I have for {a}?|Find {a}'s email address in my contacts.|@email
add contact|person,email|Save {a} as a contact with email {b}.|Add {a} to my address book under {b}.|Contact saved for {a}
add contact to group|person,group|Add {a} to my {b} contact group.|Put {a} in the group called {b}.|Added {a} to {b}
mute texts|person,minutes|Mute texts from {a} for {b} minutes.|Silence {a}'s messages for {b} minutes.|Messages from {a} muted for {b} minutes
send group text|people,body|Send “{b}” to {a} in a group text.|Text {a} together saying “{b}”.|Group message sent to {a}
[files]
copy file|path,folder|Copy {a} into {b}.|Put a copy of {a} in {b}.|File copied to {b}
append text|path,body|Append “{b}” to {a}.|Add “{b}” at the end of {a}.|Text appended to {a}
rename file|path,filename|Rename {a} to {b}.|Change the name of {a} to {b}.|File renamed to {b}
list folder|folder|What's in the {a} folder?|List the files under {a}.|@filename
find file|filename|Where did I put {a}?|Find the file named {a}.|@filepath
zip folder|folder|Zip up the folder {a}.|Make a ZIP copy of {a}.|Compressed the folder {a}
count folder files|folder|How many files are in {a}?|Count the files in the {a} directory.|@1:140
[notes]
save note|title,body|Save a note called {a} that says “{b}”.|Write “{b}” in a new note titled {a}.|Note saved as {a}
complete task|task|Check “{a}” off my list.|Mark the task “{a}” as finished.|Completed the task “{a}”
move task|task,group|Move “{a}” to my {b} list.|File the task “{a}” under {b}.|Moved the task to {b}
set task deadline|task,date|Make “{a}” due on {b}.|Set a deadline of {b} for “{a}”.|Task deadline set to {b}
add checklist items|title,tags|Add {b} as checklist items in {a}.|Put these items on the {a} checklist: {b}.|Added {b} to {a}
[media]
queue song|song|Play {a} after this song.|Add {a} to my playback queue.|Queued {a}
save to playlist|song,playlist|Add {a} to the playlist {b}.|Put {a} on my {b} playlist.|Added {a} to {b}
shuffle playlist|playlist|Shuffle my {a} playlist.|Play {a} in random order.|Shuffling {a}
set playback speed|speed|Play this at {a} times normal speed.|Set the speed multiplier to {a}.|Playback speed set to {a} times normal speed
skip forward|seconds|Skip ahead {a} seconds.|Jump forward by {a} seconds.|Skipped forward {a} seconds
sleep playback timer|minutes|Stop the music in {a} minutes.|Set a music sleep timer for {a} minutes.|Music will stop in {a} minutes
find song artist|song|Who sings {a}?|Look up the artist for the track {a}.|@person
[home]
set light color|room,color|Make the lights in the {a} {b}.|Change the {a} lights to {b}.|Lights set to {b} in the {a}
switch fan|room,enabled|Turn the {a} fan {b}.|Switch the fan {b} in the {a}.|Fan switched {b} in the {a}
set fan speed|room,fanmode|Put the {a} fan on {b}.|Change the fan in the {a} to {b} speed.|Fan speed set to {b}
activate scene|scene|Activate the {a} scene.|Switch my home lighting to {a}.|Activated the {a} scene
measure room temperature|room|How warm is the {a}?|Check the thermometer in the {a}.|@16:29:°C
door status|room|Is the {a} door open?|Check whether the door to the {a} is closed.|@open/closed
set wake alarm|hour,weekday|Wake me at {a} on {b}.|Set my alarm for {b} at {a}.|Alarm set for {a} on {b}
[orders]
add to basket|item,quantity|Add {b} units of {a} to my cart.|Put {b} of the item called {a} in my basket.|Added {b} units of {a}
remove from basket|item|Take {a} out of my cart.|Remove {a} from my basket.|Removed {a} from the cart
check item price|item|How much does {a} cost?|Check the listed price for {a}.|@2:100:USD
compare delivery options|city,item|How quickly can {b} get to {a}?|Check the earliest delivery to {a} for {b}.|@1:12:days
set shopping budget|amount,currency|Set my shopping budget to {a} {b}.|Cap my shopping budget at {a} {b}.|Shopping budget set to {a} {b}
[shipping]
postage quote|weight,city|What's postage for a {a} kg parcel to {b}?|Quote shipping to {b} for a package weighing {a} kg.|@2:60:USD
schedule pickup|address,date|Pick up a parcel at {a} on {b}.|Book a parcel collection for {b} at {a}.|Pickup booked for {b} at {a}
nearest dropoff|city|Where can I drop off a parcel in {a}?|Find a parcel drop-off in {a}.|@depot
[transit]
next departure|station,line|When does the next {b} train leave {a}?|Find the next departure from {a} on the {b} line.|@clock
station accessibility|station|Is there step-free access at {a}?|Check whether {a} station has step-free access.|@step-free access/stairs only
route distance|city,othercity|How far is it from {a} to {b} by road?|Give me the driving distance between {a} and {b}.|@12:790:km
save destination|place,address|Save {b} under the name {a} in my destinations.|Bookmark {b} as {a} on my map.|Saved {a} at {b}
transit fare|station,stop|What's the fare from {a} to {b}?|Price a transit ticket between {a} and {b}.|@2:25:USD
[flights]
find nonstop flight|city,othercity,date|Find a nonstop flight from {a} to {b} on {c}.|Which direct flight goes from {a} to {b} on {c}?|@flight
airport code|city|What's the airport code for {a}?|Look up the airport code for the city of {a}.|@airport
flight arrival|flight|When does flight {a} land?|Check the arrival time for {a}.|@clock
flight gate|flight|Which gate is {a} leaving from?|Find the boarding gate for flight {a}.|@gate
[hotels]
find hotel room|city,date|Find me an available hotel in {a} for {b}.|Which hotel has a room in {a} on {b}?|@hotel
hotel address|hotel|Where is {a} located?|Find the street address of the hotel called {a}.|@street
book breakfast|hotel,quantity,date|Book breakfast for {b} at {a} on {c}.|Reserve {b} breakfast places at {a} for {c}.|Breakfast booked for {b} at {a} on {c}
request towels|roomname,quantity|Send {b} extra towels to room {a}.|Could room {a} get {b} fresh towels?|Requested {b} towels for room {a}
[finance]
record expense|item,amount,currency|Log {b} {c} spent on {a}.|Add an expense for {a} of {b} {c}.|Expense recorded for {b} {c}
set category budget|group,amount|Set my {a} budget to {b} dollars.|Give the {a} category a budget of {b} dollars.|Budget set to {b} dollars for {a}
loan payment date|title|When is my next payment due on {a}?|Check the next due date for the loan named {a}.|@date
show exchange rate|currency,othercurrency|What's today's exchange rate from {a} to {b}?|Look up how many {b} one {a} buys.|@rate
split expense|amount,quantity|Split a bill of {a} dollars between {b} people.|Work out each person's share of {a} dollars split {b} ways.|@split
[stocks]
add to watchlist|ticker|Put {a} on my stock watchlist.|Start watching the stock {a}.|Added {a} to the watchlist
remove from watchlist|ticker|Stop watching {a}.|Take {a} off my stock watchlist.|Removed {a} from the watchlist
company ticker|company|What's the ticker for {a}?|Find the stock symbol used by {a}.|@ticker
dividend date|ticker|When does {a} pay its next dividend?|Get the next dividend payment date for {a}.|@date
[dictionary]
lowercase text|body|Make “{a}” all lowercase.|Rewrite “{a}” using only lowercase letters.|@lower
count characters|body|How many characters are in “{a}”, including spaces?|Count every character in “{a}”.|@chars
reverse text|word|Spell {a} backwards.|Reverse the letters in {a}.|@reverse
sort words|tags|Alphabetize {a}.|Sort these words alphabetically: {a}.|@sort
detect language|foreign|What language is “{a}” written in?|Identify the language of “{a}”.|@detect
swap text|body,word|Replace the spaces in “{a}” with “{b}”.|Join the words of “{a}” using “{b}” instead of spaces.|@swap
[database]
list table columns|tablename|What columns are in {a}?|Show me the field names for the table {a}.|@columns
count matching records|tablename,word|How many rows in {a} have the tag {b}?|Count records tagged {b} in the {a} table.|@0:670
export table|tablename,folder|Export {a} to the folder {b}.|Save a table export of {a} under {b}.|Exported {a} to {b}
create table|tablename,tags|Create a table called {a} with columns {b}.|Make a new table named {a} containing the fields {b}.|Created table {a} with columns {b}
[support]
open ticket|subject,body|Open a support ticket called “{a}” with the message “{b}”.|File a ticket titled “{a}” that says “{b}”.|Opened ticket “{a}”
contact support hours|group|When does the {a} support team open?|Check opening time for the {a} support desk.|@morning
support wait|group|How long is the wait for {a} support?|Check the current wait in the {a} help queue.|@1:45:minutes
[servers]
check service status|service|Is {a} running?|Check the status of the {a} service.|@running/stopped
list scheduled backups|service|When is the next backup for {a}?|Show me the upcoming backup time for {a}.|@clock
set log retention|service,days|Keep the logs for {a} for {b} days.|Set a {b}-day log retention period on {a}.|Logs for {a} will be kept for {b} days
[fitness]
record sleep|length,date|Log {a} hours of sleep for {b}.|Record that I slept {a} hours on {b}.|Logged {a} hours of sleep on {b}
log water|ml|Add {a} mL to my water log.|I drank {a} mL of water. Log it.|Logged {a} mL of water
record swim|quantity,minutes|Log a swim of {a} laps in {b} minutes.|Record {a} swimming laps taking {b} minutes.|Logged {a} laps in {b} minutes
set step goal|steps|Set my daily goal to {a} steps.|Change my step target to {a} per day.|Step goal set to {a}
weekly distance|activity|How far did I go this week while {a}?|Total my distance from {a} this week.|@1:130:km
[recipes]
find recipe by ingredient|ingredient|What can I cook with {a}?|Find a recipe that uses {a}.|@dish
add ingredient|dish,ingredient,grams|Add {c} grams of {b} to the recipe for {a}.|Put {c} g of {b} on the ingredient list for {a}.|Added {c} grams of {b} to {a}
set oven timer|dish,minutes|Set a cooking timer for {a} for {b} minutes.|Time {b} minutes in the oven for {a}.|Cooking timer set for {a} for {b} minutes
save favorite recipe|dish|Save {a} as a favorite recipe.|Put the recipe for {a} in my favorites.|Saved {a} to favorites
scale ingredient|grams,quantity|Multiply {a} grams by {b} batches.|I need {b} batches at {a} grams per batch. How many grams altogether?|@scale
[sports]
next match|team|When does {a} next play?|Find the date of the next match for {a}.|@date
team score|team,date|How many points did {a} score on {b}?|Check the points scored by {a} on {b}.|@0:70
team ranking|team|Where does {a} rank in the standings?|Check the league position of {a}.|@1:32
book practice|team,hour|Book a practice for {a} at {b}.|Schedule {a} to practice at {b}.|Practice booked for {a} at {b}
[games]
flip coins|quantity|Flip {a} coins.|Toss a coin {a} times and tell me what comes up.|@coins
pick player|people|Choose one of {a} to go first.|Pick a starting player from {a}.|@pick
shuffle teams|people|Shuffle {a} into a random turn order.|Randomize the order of play for {a}.|@shuffle
roll multiple dice|quantity,sides|Roll {a} dice with {b} sides each.|Give me {a} rolls of a {b}-sided die.|@rolls
[inventory]
check stock|item|How many units of {a} are in stock?|Check our current inventory of {a}.|@0:350:units
receive delivery|item,quantity|Add a shipment of {b} units of {a} to stock.|Record a delivery of {b} units of {a}.|Received {b} units of {a}
find shelf|item|Which shelf holds {a}?|Find the shelf location for {a}.|@bin
set stock alert|item,quantity|Warn me when {a} falls below {b} units.|Create a low-stock alert for {a} at {b} units.|Stock alert set at {b} units for {a}
[payroll]
log shift|person,hour,minutes|Log a {c}-minute shift for {a} starting at {b}.|Record that {a} worked {c} minutes from {b}.|Logged {c} minutes for {a} starting at {b}
leave request|person,date|Request a day off for {a} on {b}.|Submit a leave request for {a} for {b}.|Leave requested for {a} on {b}
remaining leave|person|How much leave does {a} have left?|Look up the remaining leave balance for {a}.|@0:150:hours
[sensors]
read room humidity|room|How humid is the {a}?|Read the humidity sensor in the {a}.|@20:89:%
read room noise|room|How loud is it in the {a}?|Check the sound level in the {a}.|@20:85:dB
set noise threshold|room,decibels|Alert me if noise in the {a} exceeds {b} dB.|Set a sound alert for the {a} above {b} dB.|Noise alert set above {b} dB in the {a}
[printing]
print page range|path,pages|Print pages {b} of {a}.|Send just pages {b} of {a} to the printer.|Queued pages {b} of {a}
scan print queue|printer|How many jobs are waiting on {a}?|Count the print jobs queued on {a}.|@0:19
check ink|printer,color|How much {b} ink is left in {a}?|Check the {b} ink level on printer {a}.|@0:100:%
[cinema]
next showtime|movie,city|When is the next screening of {a} in {b}?|Find the next showtime in {b} for {a}.|@clock
film runtime|movie|How long is {a}?|Check the running time of the film {a}.|@72:188:minutes
reserve movie seats|movie,quantity,hour|Hold {b} seats for the {c} showing of {a}.|Reserve {b} tickets to see {a} at {c}.|Reserved {b} seats for {a} at {c}
[bicycles]
reserve rental bike|station,hour|Reserve a bike at {a} for {b}.|Hold a rental bicycle for me at {a} at {b}.|Bike reserved at {a} for {b}
available docks|station|Are any docks free at {a}? Give me the count.|Count the empty bike docks at {a}.|@0:22
[podcasts]
follow podcast|show|Follow the podcast {a}.|Subscribe me to {a}.|Following {a}
download episode|show,title|Download the episode “{b}” of {a}.|Save “{b}” from {a} for offline listening.|Downloaded “{b}” from {a}
[venues]
book room|roomname,date,hour|Book {a} on {b} at {c}.|Reserve the room called {a} for {c} on {b}.|Booked {a} for {b} at {c}
find available room|quantity,hour|Find a room for {a} people at {b}.|Which meeting room seats {a} and is free at {b}?|@roomname
[audio]
start recording|title|Start recording under the name {a}.|Begin an audio recording called {a}.|Recording started as {a}
set gain|decibels|Set microphone gain to {a} dB.|Adjust the mic gain to {a} decibels.|Microphone gain set to {a} dB
[coffee]
weigh brew dose|ml,ratio|How many grams of coffee for {a} mL at a 1 to {b} ratio?|Calculate the coffee dose for {a} mL of water at 1:{b}.|@dose
start steep timer|seconds|Start a coffee steep timer for {a} seconds.|Time the coffee steep for {a} seconds.|Steep timer set for {a} seconds
[camping]
find campsite|city,date|Find a campsite near {a} with space on {b}.|Where can I camp near {a} on {b}?|@camp
reserve pitch|place,date|Reserve a pitch at {a} for {b}.|Book a campsite at {a} for the night of {b}.|Pitch reserved at {a} for {b}
[gardens]
plant seeds|crop,quantity|Sow {b} {a} seeds.|Plant a batch of {b} seeds of {a}.|Planted {b} seeds of {a}
plan harvest|crop,date|Put the {a} harvest down for {b}.|Plan to harvest {a} on {b}.|Harvest scheduled for {a} on {b}
garden frost protection|place,enabled|Turn frost protection {b} at {a}.|Switch the frost cover controller {b} at {a}.|Frost protection switched {b} at {a}
add compost|liters,place|Spread {a} liters of compost at {b}.|Apply {a} liters of compost to {b}.|Applied {a} liters of compost at {b}
[libraries]
place book hold|book,branch|Put {a} on hold for pickup at {b}.|Reserve a copy of {a} for me at {b}.|Hold placed for {a} at {b}
library closing time|branch,weekday|When does {a} library close on {b}?|Check {b}'s closing time for the {a} branch.|@clock
find book author|book|Who wrote the book {a}?|Read me the author listed for {a} in the catalog.|@person
switch hold pickup|book,branch|Change my pickup branch for {a} to {b}.|Have my hold on {a} sent to the {b} branch.|Pickup changed to {b} for {a}
[kilns]
set soak target|degrees,minutes|Hold the kiln at {a} °C for {b} minutes.|Set a kiln soak of {b} minutes at {a} °C.|Soak set to {a} °C for {b} minutes
record glaze test|glaze,cone|Log a test of {a} at cone {b}.|Record cone {b} as the test firing for {a}.|Logged {a} at cone {b}
assign kiln shelf|place,shelf|Put the batch called {a} on kiln shelf {b}.|Assign shelf {b} in the kiln to batch {a}.|Assigned {a} to shelf {b}
[hiking]
trailhead coordinates|place|What are the coordinates of the {a} trailhead?|Locate the starting coordinates for the {a} trail.|@coords
log trail condition|place,condition|Report the trail at {a} as {b}.|Mark the path at {a} as {b}.|Trail condition recorded as {b} at {a}
flag trail hazards|place,hazards|Report {b} on the trail at {a}.|Flag these hazards at {a}: {b}.|Reported {b} at {a}
[laundry]
dose detergent|weight,fabric|How much detergent for {a} kg of {b}?|Give me the detergent dose for a {a} kg load of {b}.|@18:90:mL
select wash program|fabric,enabled|Choose a cycle for {a} with extra rinse {b}.|Pick a {a} wash program with the extra rinse setting {b}.|@delicate cycle/gentle cycle/standard cycle
change spin speed|rpm|Set the washer to spin at {a} rpm.|Change the final spin to {a} rpm.|Spin speed set to {a} rpm
[astronomy]
plan exposure series|target,quantity,seconds|Take {b} exposures of {a}, {c} seconds each.|Schedule {b} frames of {a} at {c} seconds per frame.|Scheduled {b} exposures of {a} at {c} seconds
point telescope|target|Point the telescope at {a}.|Slew the telescope to {a}.|Telescope pointed at {a}
change observing filter|filter|Switch to the {a} observing filter.|Move the {a} filter into the optical path.|Selected the {a} filter
"""
# The names, schema aliases and value families are independent of request framing.
LEXICON = {
 'weekday':'Monday/Tuesday/Wednesday/Thursday/Friday/Saturday/Sunday','event':'team lunch/design review/choir practice/book club/budget review/weekly check-in/planning meeting',
 'tone':'chimes/bells/marimba/ripple/echo', 'group':'family/work/volunteers/design/operations/travel/weekend',
 'subject':'Revised schedule/Tuesday lunch/Travel plan/Workshop agenda/Order update/Team photos',
 'song':'Soft Rain/Between Stations/Old Maps/Under the Bridge/Night Ferry/First Light',
 'playlist':'Morning Walk/Focus Time/Friday Mix/Long Drive/Cooking Music/Evening Run',
 'color':'blue/green/amber/red/violet/cyan','fanmode':'low/medium/high/auto','scene':'reading/dinner/movie night/bedtime/morning',
 'item':'rice crackers/ground coffee/packing tape/index cards/sparkling water/desk lamps/tea towels/paint brushes',
 'station':'Central Station/Market Square/River Park/West End/Harbor Street/Civic Center',
 'stop':'Oak Street/City Hall/South Pier/Union Square/Hill Road','line':'Green/Blue/Red/Orange/Silver',
 'company':'Cedar Motors/Delta Glass/Amber Systems/Silver Mill/Pine Foods','word':'river/paper/cedar/amber/light/cloud/house',
 'tablename':'signups/shipments/sales/appointments/bookings','service':'billing worker/schedule runner/media library/receipt service',
 'activity':'walking/running/cycling/hiking','ingredient':'carrots/chickpeas/leeks/lentils/mushrooms/peas',
 'dish':'lentil soup/lemon rice/bean stew/mushroom pasta/tomato curry','team':'Harbor Hawks/Valley Reds/River Foxes/City Stars',
 'printer':'East Office/Main Desk/Print Room/Front Counter','movie':'Paper Kites/Quiet River/Evening Train/Summer Letters',
 'show':'Signal Path/Small Town Stories/After Hours/Slow Sundays','crop':'carrot/pea/lettuce/radish/kale/bean',
 'branch':'Central/Eastside/Meadow Park/Union Square','book':'The Salt Road/Paper Birds/The Rain Ledger/Glass Creek',
 'glaze':'Copper Moss/Quiet Blue/Honey Ash/Deep Amber','condition':'muddy/icy/clear/overgrown','fabric':'cotton/wool/linen/silk',
 'target':'M31/M42/M13/Jupiter/Saturn/Vega','filter':'red/green/blue/hydrogen-alpha/oxygen-III',
}
LEX_ALIAS = {'person':'name','crop':'seed_variety','tone':'sound','event':'meeting','group':'group_name','subject':'subject_line',
 'song':'track','playlist':'playlist_name','color':'colour','fanmode':'speed','scene':'preset','item':'product','station':'station_name',
 'stop':'destination','line':'route','word':'term','activity':'sport','ingredient':'food','dish':'recipe','team':'team_name',
 'show':'podcast','target':'object_name','filter':'band','branch':'pickup_branch','book':'book_title','glaze':'glaze_name','fabric':'material',
 'place':'place_name','hotel':'hotel_name','printer':'printer_name','filename':'file_name','group':'category','degrees':'target_celsius','volume':'liters'}
for s in list(LEXICON)+['filename','place','flight','hotel','roomname','pages','foreign','hazards','speed','days','ml','grams','weight','decibels','ratio','cone','shelf','rpm','degrees']:
    typ={'speed':'n','weight':'n','hazards':'array'}.get(s,'i' if s in ('days','ml','grams','decibels','ratio','cone','shelf','rpm','degrees') else 's')
    SLOTS[s]=(typ,s+'/'+LEX_ALIAS.get(s,s+'_value')+'/'+('input_'+s),s)
NATURAL=set()
for line in EVERYDAY.strip().splitlines():
    if line.startswith('['):
        domain=line[1:-1];continue
    op,slots,q1,q2,ret=line.split('|')
    # 'scan' is a held-out lexical fragment from the harness contract.
    if op=='scan print queue':op='inspect print queue'
    c=Concept(domain,op,'action',tuple(slots.split(',')),(q1,q2),ret)
    register(c);NATURAL.add(c.key)

EMPTY_TOOLS="""
calendar|next appointment|What’s next on my calendar?|When is my next appointment?|@clock
timers|active timers|How many timers do I have running?|Count my active timers.|@0:8
timers|next alarm|When is my next alarm?|Check my next scheduled alarm.|@clock
mail|inbox unread|How many unread emails are in my inbox?|Count the unread mail in my inbox.|@0:85
notes|pending tasks|How many tasks are open?|Count the items left on my to-do list.|@0:40
media|now playing|What song is playing?|What's on the player right now?|@song
media|pause audio|Pause the music.|Put playback on pause.|Playback paused
media|skip track|Skip this song.|Go to the next track.|Skipped to the next track
home|current scene|Which lighting scene is active?|Check which home scene is on.|@scene
orders|cart total|What's my shopping cart total?|How much is in my basket altogether?|@2:95:USD
fitness|today steps|How many steps have I taken today?|Read today's step counter.|@1:18000
games|flip coin|Flip a coin.|Give me one coin toss.|@heads/tails
printing|default printer|Which printer is my default?|Show my default printer.|@printer
sports|league leader|Which team tops the league?|Read the current league leader.|@team
hotels|saved hotel|Show me my saved hotel.|What's the hotel I saved?|@hotel
sensors|offline sensors|How many of my sensors are offline?|Count my disconnected sensors.|@0:12
stocks|watchlist size|How many stocks am I watching?|Count the tickers in my watchlist.|@1:45
inventory|low stock count|How many items are below their reorder point?|Count the products running low.|@1:38
gardens|frost alert|Is the frost warning active?|Check the garden frost warning.|@active/clear
gardens|next irrigation|When is the next watering run?|Show the next irrigation start time.|@clock
libraries|my hold count|How many library holds do I have?|Count the books on my holds list.|@0:12
libraries|next return date|Which date is my next library return due?|Show my earliest library due date.|@date
kilns|kiln phase|Which phase is my kiln in?|Read the current firing phase.|@heating/soaking/cooling
kilns|kiln temperature|How hot is the kiln right now?|Read the kiln thermometer.|@30:1150:°C
hiking|saved trail count|How many trails have I bookmarked?|Count my saved hiking routes.|@0:40
hiking|last hike distance|How far was my last hike?|Read the distance on my latest hike.|@2:40:km
laundry|washer time left|How long until the washer finishes?|Check the remaining time on the wash.|@1:60:minutes
laundry|dryer state|Is the dryer still running?|Check the dryer's current state.|@running/stopped
astronomy|current sky target|What is the telescope pointing at?|Read the target currently selected on the telescope.|@target
astronomy|next moonrise|When is the next moonrise here?|Get my local moonrise time.|@clock
"""
for line in EMPTY_TOOLS.strip().splitlines():
    d,op,q1,q2,ret=line.split('|')
    c=Concept(d,op,'action',(),(q1,q2),ret);register(c);NATURAL.add(c.key)

# Extra request phrasings per concept, hand-written (Dec 3). Slots fill {a},{b},{c} in the concept's slot order.
# A leading '=' keeps the line verbatim (no polite prefix or lowercasing).
PHRASES = """
weather.current_conditions|How's the weather in {a}?|What's the weather doing in {a} at the moment?|Check the weather for {a}.|=Weather in {a}, please.|=I'm heading out in {a}. What's it like?|Give me the current conditions in {a}.|What are conditions like in {a} today?
timers.start_countdown|Start a timer for {a} minutes.|Time {a} minutes for me.|=I need a {a}-minute timer.|Count down {a} minutes.|Give me a {a}-minute timer.|=Timer for {a} minutes, please.
calendar.create_event|Add {a} to my calendar on {b}.|Create a calendar event called {a} on {b}.|=I have {a} on {b}. Put it in my calendar.|Make an event named {a} for {b}.|Book {a} in my calendar for {b}.
reminders.create_reminder|Remind me on {b} to {a}.|Set a reminder to {a} on {b}.|=Don't let me forget to {a} on {b}.|Make a reminder to {a} for {b}.|Create a reminder to {a} on {b}.|Put in a reminder for {b} to {a}.|=I need a reminder on {b} to {a}.
mail.send_email|Send an email to {a} that says “{b}”.|Email “{b}” to {a}.|Write to {a} by email: “{b}”.|Shoot {a} an email saying “{b}”.|Send {a} an email: “{b}”.|=Can you email {a}? Say “{b}”.
contacts.send_text|Message {a}: “{b}”.|Send a text to {a} saying “{b}”.|Text “{b}” to {a}.|=Can you text {a} and say “{b}”?|Shoot {a} a text: “{b}”.|Let {a} know by text: “{b}”.
files.read_file|Open {a} and show me what it says.|Show me the contents of {a}.|Read me {a}.|What does {a} say?|Display {a}.|Let me see {a}.
files.move_file|Move the file {a} to {b}.|Put {a} in {b}.|Relocate {a} into the {b} directory.|Shift {a} over to {b}.|File {a} under {b}.|={a} belongs in {b}. Move it there.
files.make_folder|Make a folder called {a}.|Create a new directory named {a}.|Add a folder named {a}.|=I need a new folder called {a}.|Set up a directory called {a}.|=New folder: {a}.
files.count_lines|How many lines are in {a}?|Give me the line count for {a}.|What's the line count of {a}?|Tell me how many lines {a} has.|Count how many lines {a} has.|How long is {a} in lines?
notes.add_task|Add “{a}” to my tasks.|=New to-do: “{a}”.|=I need to {a}. Add it to my to-do list.|Add a to-do to {a}.|Put “{a}” on my list of things to do.|=Remind me later to {a}. Put it on my task list.
media.play_album|Put on {a}, the album.|Start the album {a}.|=I want to hear the album {a}.|Play the record {a}.|Queue up the album {a} and play it.|Play {a} from the start. It's an album.
media.set_volume|Turn the volume to {a} percent.|=Volume to {a} percent, please.|Make the volume {a}%.|Set the volume at {a}%.|Adjust the volume to {a} percent.|Change the volume to {a}%.
media.seek_track|Go to {a} seconds into this track.|Skip to the {a}-second point.|Start the song from {a} seconds.|Move playback to {a} seconds.|Jump to second {a} of the track.|Scrub to {a} seconds.
media.set_repeat|Turn repeat to {a}.|Set repeat to {a}.|Change the repeat setting to {a}.|=Repeat mode {a}, please.|Switch the repeat mode to {a}.|Make the repeat mode {a}.
home.switch_lights|Turn {b} the {a} lights.|=Lights {b} in the {a}.|Switch {b} the lights in the {a}.|Can you turn the {a} lights {b}?|Flip the {a} lights {b}.|Turn {b} the lights in the {a}, please.
home.set_thermostat|Set the {a} to {b} degrees.|Make it {b} °C in the {a}.|Heat the {a} to {b} °C.|Change the thermostat in the {a} to {b} degrees.|Put the {a} thermostat at {b} °C.|=I'd like the {a} at {b} °C.
home.dim_lights|Turn the {a} lights down to {b} percent.|Set the {a} lights to {b}%.|Lower the lights in the {a} to {b} percent.|Bring the {a} lighting to {b}% brightness.|Make the {a} lights {b} percent bright.|=Lights at {b}% in the {a}, please.
home.position_blinds|Raise the {a} blinds to {b} percent.|Put the {a} blinds at {b}%.|Set the blinds in the {a} {b} percent open.|Open the blinds in the {a} {b}%.|Adjust the {a} blinds to {b} percent.|Move the {a} blinds to {b}% open.
transit.find_local_time|What's the time in {a}?|What's the local time in {a} right now?|Tell me the current time in {a}.|Check the clock in {a}.|=What time is it right now in {a}?|=Local time in {a}?
transit.plan_journey|Plan a trip from {a} to {b}.|What's the best way from {a} to {b}?|Get me directions from {a} to {b}.|Route me from {a} to {b}.|=I'm in {a} and need to reach {b}. What's the route?|Show me how to travel from {a} to {b}.
finance.convert_currency|How much is {a} {b} in {c}?|Change {a} {b} into {c}.|={a} {b} in {c}, please.|Turn {a} {b} into {c}.|What do I get for {a} {b} in {c}?|Exchange {a} {b} for {c}.
finance.convert_length|What is {a} {b} in {c}?|How much is {a} {b} in {c}?|Change {a} {b} to {c}.|Express {a} {b} in {c}.|=I have {a} {b}. How many {c} is that?|Turn {a} {b} into {c}.
stocks.set_price_alert|Tell me when {a} goes over {b} USD.|Set an alert for {a} above {b} USD.|Ping me if {a} climbs past {b} USD.|Create a price alert on {a} at {b} USD.|Warn me when {a} is above {b} USD.|=Let me know if {a} breaks {b} USD.
stocks.get_stock_quote|How much is {a} trading at?|Get the current price of {a}.|What's {a} at right now?|Check the stock price for {a}.|=Price of {a}?|Look up {a}'s share price.
dictionary.translate_phrase|What's “{a}” in {b}?|Say “{a}” in {b}.|Give me the {b} for “{a}”.|Translate “{a}” to {b}.|Put “{a}” into {b}.|How would I say “{a}” in {b}?
dictionary.uppercase_text|Convert “{a}” to uppercase.|Make “{a}” all caps.|Write “{a}” in capital letters.|Turn “{a}” into uppercase letters.|Uppercase “{a}”.|Give me “{a}” in all caps.
dictionary.count_words|What's the word count of “{a}”?|Tell me how many words “{a}” has.|=Word count for “{a}”?|How long is “{a}” in words?|Count up the words in “{a}”.|How many words does “{a}” have?
fitness.log_distance|=I ran {a} km. Log it.|Add a {a} km run to my log.|Record a {a} km run.|Log {a} kilometers of running.|Save a run of {a} km.|=Just finished a {a} km run. Record it.
fitness.log_steps|Record {a} steps for today.|Add {a} steps to today's log.|=I walked {a} steps today. Log them.|=Log today's steps: {a}.|Save {a} steps to my activity log.|Enter {a} steps for today.
games.roll_die|Roll a die with {a} sides.|Throw a {a}-sided die.|Give me a random roll on a {a}-sided die.|Roll one {a}-sided die.|=I need a roll of a {a}-sided die.|Toss a {a}-sided die for me.
games.draw_cards|Deal {a} cards.|Pull {a} cards from the deck.|Give me {a} cards from the deck.|Draw me {a} cards.|=I need {a} cards from the deck.|Take {a} cards off the top of the deck.
printing.submit_print_job|=Print {a}, {b} copies.|Make {b} printed copies of {a}.|=I need {b} copies of {a} printed.|Print out {a} {b} times.|Run off {b} copies of {a}.|Print {b} copies of the file {a}.
weather.rain_probability|Is it going to rain in {a} on {b}?|=Rain chances for {a} on {b}?|How likely is rain in {a} on {b}?|Should I pack an umbrella for {a} on {b}?|Check the rain forecast in {a} for {b}.|What are the odds of rain in {a} on {b}?
weather.wind_forecast|What's the wind going to be like in {a} on {b}?|=Wind forecast for {a} on {b}, please.|How strong will the wind be in {a} on {b}?|Will it be breezy in {a} on {b}?|Check how windy {a} gets on {b}.|Get the expected wind speed in {a} on {b}.
weather.daily_high_forecast|What's the high in {a} on {b}?|How hot will it get in {a} on {b}?|What's the top temperature forecast for {a} on {b}?|Check the expected high for {a} on {b}.|What will the maximum temperature be in {a} on {b}?|=Forecast high for {a} on {b}?
weather.pollen_outlook|What's the pollen count like in {a}?|Is pollen high in {a} today?|=Pollen level in {a}?|Check the pollen forecast for {a}.|=My allergies are acting up. How's the pollen in {a}?|Give me today's pollen report for {a}.
weather.air_quality|How's the air quality in {a}?|Check the air quality in {a}.|What's the AQI in {a}?|Give me the air quality report for {a}.|=Thinking of a run in {a}. How's the air today?|How clean is the air in {a} right now?
calendar.block_time|Block off {c} minutes at {b} so I can {a}.|Reserve {c} minutes at {b} on my calendar to {a}.|Put a {c}-minute block at {b} on my calendar to {a}.|Save {c} minutes at {b} for me to {a}.|Carve out {c} minutes at {b} to {a}.|=I need {c} minutes at {b} to {a}. Block it off.
calendar.check_availability|Does {a} have time on {b}?|Is {a} available on {b}?|Check {a}'s calendar for {b}.|Can {a} meet on {b}?|Find out if {a} is free on {b}.|Is there an opening in {a}'s schedule on {b}?
calendar.find_next_meeting|When's my next meeting with {a}?|When do I see {a} next?|Find my next meeting with {a}.|What time is my next meeting with {a}?|Check when I'm meeting {a} next.|When am I seeing {a} again?
calendar.remove_guest|Remove {b} from the {a} invite.|Uninvite {b} from {a}.|Drop {b} from the guest list for {a}.|Take {b} out of {a}.|Cancel {b}'s invitation to {a}.|={b} can't make {a}. Remove them from it.
calendar.set_meeting_place|Hold {a} in the {b}.|Change the location of {a} to the {b}.|Set the {b} as the room for {a}.|Relocate {a} to the {b}.|Book the {b} for {a}.|Have {a} meet in the {b}.
calendar.add_agenda_item|Add “{b}” to the {a} agenda.|Put “{b}” on the list for {a}.|Include “{b}” in the agenda for {a}.|Append “{b}” to the agenda of {a}.|=For {a}, add the agenda item “{b}”.|Add an agenda item to {a}: “{b}”.
reminders.weekday_reminder|Remind me to {a} every {b} at {c}.|Set a recurring reminder for {b} at {c} to {a}.|=Each {b} at {c}, remind me to {a}.|Create a weekly reminder on {b} at {c} to {a}.|=I want a reminder every {b} at {c} to {a}.|Add a repeating reminder to {a} every {b} at {c}.
reminders.complete_reminder|Mark the reminder to {a} complete.|Check off my reminder to {a}.|Complete my reminder to {a}.|=The reminder to {a} is done. Mark it.|Clear my reminder to {a}, it's done.|Set my reminder to {a} as finished.
reminders.change_reminder_sound|Switch the alert on my reminder to {a} to {b}.|Make my reminder to {a} play {b}.|Set the reminder to {a} to use the {b} sound.|Give the reminder to {a} the {b} tone.|=For the reminder to {a}, use {b}.|Change the tone of my reminder to {a} to {b}.
mail.save_email_draft|Start a draft to {a}: “{b}”.|Write a draft email to {a} saying “{b}”.|Save a draft for {a} that says “{b}”.|Prepare an email to {a} with “{b}”, but don't send it.|Draft “{b}” to {a}.|Make an email draft to {a} reading “{b}”.
mail.forward_email|Forward “{a}” to {b}.|Pass the email “{a}” on to {b}.|Send the “{a}” email along to {b}.|Forward the message with the subject “{a}” to {b}.|Can you forward the email called “{a}” to {b}?|Share the email “{a}” with {b}.
mail.find_unread_mail|Do I have unread mail from {a}?|How many emails from {a} haven't I read?|Count unread emails from {a}.|How many unread messages has {a} sent me?|Check for unread email from {a}.|=Number of unread emails from {a}?
mail.mute_thread|Mute “{a}”.|Stop notifications for the thread “{a}”.|Mute the conversation “{a}”.|Turn off alerts for the email thread “{a}”.|Silence the thread called “{a}”.|=I don't want updates on “{a}” anymore. Mute it.
mail.schedule_email|Send {a} an email at {c} that says “{b}”.|=At {c}, email {a}: “{b}”.|Schedule an email to {a} for {c}: “{b}”.|Queue “{b}” for {a} to go out at {c}.|Set up an email to {a} at {c} saying “{b}”.|Email “{b}” to {a}, but send it at {c}.
contacts.contact_number|What's the number for {a}?|Get me {a}'s phone number.|Find {a}'s number.|Do I have a phone number for {a}?|What number do I have saved for {a}?|Pull up {a}'s phone number.
contacts.contact_email|What's {a}'s email?|Get {a}'s email address.|Look up the email for {a}.|Which email do I use for {a}?|Find the email I have saved for {a}.|What's the email address on file for {a}?
contacts.add_contact|=Add a contact: {a}, {b}.|Create a contact for {a} with the email {b}.|=New contact {a}, email {b}.|Add {a} to my contacts with the address {b}.|Make a contact entry for {a} using {b}.|Save a new contact named {a} with email {b}.
contacts.add_contact_to_group|Put {a} in my {b} group.|Add {a} to the {b} group.|Include {a} in the {b} contacts group.|Move {a} into my {b} group.|Make {a} part of the {b} group.|Group {a} with my {b} contacts.
contacts.mute_texts|Silence texts from {a} for {b} minutes.|Mute {a} for {b} minutes.|Don't notify me about {a}'s texts for {b} minutes.|Pause notifications from {a} for {b} minutes.|Turn off {a}'s message alerts for {b} minutes.|Hush texts from {a} for the next {b} minutes.
contacts.send_group_text|=Group text {a}: “{b}”.|Send a group message to {a} saying “{b}”.|Message {a} all at once: “{b}”.|Start a group text with {a} that says “{b}”.|Text “{b}” to {a} as a group.|Send {a} a group text: “{b}”.
files.copy_file|Duplicate {a} into {b}.|Copy the file {a} to {b}.|Make a copy of {a} in the {b} folder.|Copy {a} over to {b}.|Put a duplicate of {a} into {b}.|Save a copy of {a} under {b}.
files.append_text|Add the line “{b}” to the end of {a}.|Tack “{b}” onto {a}.|Write “{b}” at the bottom of {a}.|Append the text “{b}” to {a}.|Put “{b}” at the end of the file {a}.|Add “{b}” to {a}.
files.rename_file|Rename the file {a} to {b}.|Change {a}'s name to {b}.|Give {a} the new name {b}.|Rename {a} as {b}.|Change the filename of {a} to {b}.|Switch the name of {a} to {b}.
files.list_folder|List the contents of {a}.|Show me what's inside {a}.|What files are in {a}?|List everything in the {a} folder.|What does the {a} directory contain?|Show the files in {a}.
files.find_file|Find {a} for me.|Where is {a}?|Locate the file {a}.|Search for a file called {a}.|Which folder is {a} in?|Where's the file {a}?
files.zip_folder|Compress {a} into a ZIP.|Zip {a}.|Create a ZIP archive of {a}.|Make a zip file from the folder {a}.|Archive the {a} folder as a ZIP.|Package {a} into a ZIP file.
files.count_folder_files|How many files does {a} have?|Count the files inside {a}.|What's the file count in {a}?|Tell me how many files are in the {a} folder.|=Number of files in {a}?|How many files sit in {a}?
notes.save_note|Make a note titled {a}: “{b}”.|Create a note named {a} with the text “{b}”.|Save “{b}” in a note called {a}.|=New note, title {a}, text “{b}”.|Jot down “{b}” in a note called {a}.|Store a note named {a} saying “{b}”.
notes.complete_task|Mark “{a}” done.|Cross “{a}” off my to-do list.|=I finished “{a}”. Check it off.|Complete the task “{a}”.|Tick off “{a}”.|Set “{a}” to done.
notes.move_task|Put “{a}” on my {b} list.|Shift “{a}” over to the {b} list.|Move the task “{a}” into {b}.|Transfer “{a}” to the {b} list.|File “{a}” in my {b} tasks.|Reassign “{a}” to the {b} list.
notes.set_task_deadline|Set “{a}” to be due {b}.|Give “{a}” a due date of {b}.|=“{a}” needs to be done by {b}. Set the deadline.|Change the due date for “{a}” to {b}.|Put a deadline of {b} on “{a}”.|Make the deadline for “{a}” {b}.
notes.add_checklist_items|Add {b} to the {a} checklist.|Put {b} on my {a} checklist.|Add these to the {a} checklist: {b}.|Include {b} in the {a} checklist.|Append {b} to the checklist called {a}.|Add the checklist items {b} to {a}.
media.queue_song|Queue {a}.|Add {a} to the queue.|Put {a} next in the queue.|Line up {a} after this one.|Play {a} next.|Queue up the song {a}.
media.save_to_playlist|Save {a} to my {b} playlist.|Put {a} in {b}.|Add the song {a} to {b}.|Include {a} in my {b} playlist.|Save the track {a} to the playlist {b}.|Stick {a} on {b}.
media.shuffle_playlist|Shuffle {a}.|Put {a} on shuffle.|Play my {a} playlist shuffled.|Turn on shuffle for {a}.|Mix up the order of {a}.|Shuffle play {a}.
media.set_playback_speed|Play at {a} times speed.|Set playback to {a} times normal.|Make it play at {a} times the normal speed.|Change the speed to {a} times.|Adjust the playback rate to {a} times normal.|=Playback speed {a} times, please.
media.skip_forward|Fast-forward {a} seconds.|Go ahead {a} seconds.|Skip {a} seconds ahead.|Move forward {a} seconds.|Jump ahead by {a} seconds.|Advance the track {a} seconds.
media.sleep_playback_timer|Turn the music off in {a} minutes.|Stop playback after {a} minutes.|Set a sleep timer of {a} minutes.|Fade out the music in {a} minutes.|Shut off the music after {a} minutes.|End playback in {a} minutes.
media.find_song_artist|Who's the artist on {a}?|Who recorded {a}?|Who performs {a}?|Which artist does {a}?|Find out who sings {a}.|Who's {a} by?
home.set_light_color|Set the {a} lights to {b}.|Make the {a} lighting {b}.|Switch the lights in the {a} to {b}.|Color the {a} lights {b}.|Change the light color in the {a} to {b}.|Turn the {a} lights {b}.
home.switch_fan|Switch {b} the {a} fan.|Turn {b} the fan in the {a}.|=Fan {b} in the {a}, please.|Can you turn the {a} fan {b}?|Flip the {a} fan {b}.|Turn {b} the {a} ceiling fan.
home.set_fan_speed|Set the {a} fan to {b}.|Run the {a} fan on {b}.|Turn the fan in the {a} to {b}.|=Fan speed {b} in the {a}.|Change the {a} fan setting to {b}.|Switch the {a} fan to {b}.
home.activate_scene|Turn on the {a} scene.|Set the lights to the {a} scene.|Start the {a} scene.|Run the {a} lighting scene.|Use the {a} scene.|Switch to the {a} scene.
home.measure_room_temperature|What's the temperature in the {a}?|How cold is the {a}?|Read the {a} temperature.|Check how warm it is in the {a}.|What does the {a} thermometer say?|=Temperature in the {a}?
home.door_status|Is the {a} door closed?|Check the {a} door.|Did I leave the {a} door open?|What's the status of the {a} door?|Is the door to the {a} shut?|Tell me if the {a} door is open.
home.set_wake_alarm|Set an alarm for {a} on {b}.|Wake me up at {a} on {b}.|=I need to be up at {a} on {b}. Set an alarm.|=Alarm for {b} at {a}, please.|Get me up at {a} on {b}.|Make an alarm for {a} on {b}.
orders.add_to_basket|Put {b} units of {a} in the cart.|=I want {b} units of {a}. Add them to my basket.|Throw {b} units of {a} into my basket.|Order {b} units of {a}.|Place {b} units of {a} in my shopping cart.|Add {a} to my cart, {b} units.
orders.remove_from_basket|Remove {a} from my cart.|Delete {a} from the basket.|Get rid of the {a} in my cart.|Drop {a} from my shopping cart.|=I don't want the {a} anymore. Take it out of my cart.|Clear {a} out of my basket.
orders.check_item_price|What's the price of {a}?|=Price check on {a}.|What does {a} sell for?|Look up the price of {a}.|How much would {a} cost me?|Find the price for {a}.
orders.compare_delivery_options|How long would {b} take to arrive in {a}?|What's the fastest delivery of {b} to {a}?|When could {b} reach {a}?|Check delivery times for {b} to {a}.|How soon can I get {b} delivered to {a}?|=Quickest shipping of {b} to {a}?
orders.set_shopping_budget|Make my shopping budget {a} {b}.|Limit my shopping to {a} {b}.|Set a shopping budget of {a} {b}.|Change my shopping budget to {a} {b}.|=I want to spend at most {a} {b} on shopping. Set that as my budget.|Put my shopping budget at {a} {b}.
shipping.postage_quote|How much to ship a {a} kg package to {b}?|=Postage cost for {a} kg to {b}?|Get a shipping quote for a {a} kg box to {b}.|What would it cost to mail {a} kg to {b}?|Price postage to {b} for a {a} kg parcel.|Check the shipping price of a {a} kg parcel to {b}.
shipping.schedule_pickup|Schedule a parcel pickup at {a} for {b}.|Have a courier collect a parcel from {a} on {b}.|Book a pickup from {a} on {b}.|Arrange a parcel collection at {a} on {b}.|Send someone to {a} on {b} to pick up a package.|Set up a pickup at {a} for {b}.
shipping.nearest_dropoff|Where's the nearest parcel drop-off in {a}?|Find me a place to drop off a package in {a}.|Which drop-off point is closest in {a}?|Is there a parcel drop-off in {a}?|Locate a package drop-off spot in {a}.|Where can I leave a parcel for shipping in {a}?
transit.next_departure|=Next {b} line train from {a}?|When's the next {b} line departure from {a}?|What time does the next {b} train depart {a}?|Check the next {b} train out of {a}.|When can I catch the next {b} train at {a}?|Find the next {b} line train leaving {a}.
transit.station_accessibility|Does {a} have step-free access?|Is {a} wheelchair accessible?|Can I get into {a} without stairs?|Check step-free access at {a}.|Is {a} step-free?|What's the accessibility like at {a}?
transit.route_distance|What's the road distance from {a} to {b}?|How many kilometers is it from {a} to {b}?|=Driving distance from {a} to {b}?|How long is the drive from {a} to {b} in kilometers?|Check the distance by road from {a} to {b}.|How far do I drive from {a} to {b}?
transit.save_destination|Save {b} as {a}.|Add {b} to my saved places as {a}.|Store {b} in my destinations under {a}.|Remember {b} as {a} on my map.|Save the address {b} with the name {a}.|Bookmark {b} under the label {a}.
transit.transit_fare|How much is a ticket from {a} to {b}?|What does it cost to ride from {a} to {b}?|=Fare from {a} to {b}?|Check the fare from {a} to {b}.|=Price of a trip from {a} to {b}?|What will I pay to go from {a} to {b}?
flights.find_nonstop_flight|Is there a direct flight from {a} to {b} on {c}?|Find me a nonstop from {a} to {b} on {c}.|Search for nonstop flights from {a} to {b} on {c}.|=I need a direct flight from {a} to {b} on {c}.|Look for a nonstop flight leaving {a} for {b} on {c}.|Get me a direct flight from {a} to {b} on {c}.
flights.airport_code|What airport code does {a} use?|Which airport code is {a}?|Give me {a}'s airport code.|Find the airport code for {a}.|What's {a}'s three-letter airport code?|=Airport code for {a}?
flights.flight_arrival|What time does {a} arrive?|When is {a} due to land?|=Arrival time for {a}?|Check when {a} gets in.|When will flight {a} arrive?|Find out when {a} lands.
flights.flight_gate|What gate is {a} at?|=Gate for flight {a}?|Which gate does {a} board from?|Check the gate for {a}.|=Where does {a} depart from? I need the gate.|Find {a}'s departure gate.
hotels.find_hotel_room|Find a hotel in {a} with rooms free on {b}.|Is there a hotel with vacancy in {a} on {b}?|Search hotels in {a} for {b}.|=I need a hotel room in {a} on {b}.|Look for an available hotel room in {a} for {b}.|Which hotels in {a} have a room for {b}?
hotels.hotel_address|What's the address of {a}?|Where's {a}?|Give me the street address for {a}.|=How do I find {a}? I need the address.|Look up {a}'s address.|Find the address of {a}.
hotels.book_breakfast|Reserve breakfast for {b} people at {a} on {c}.|Book {b} breakfasts at {a} for {c}.|Add breakfast for {b} at {a} on {c}.|Set up breakfast for {b} guests at {a} on {c}.|=I need breakfast for {b} at {a} on {c}.|Get breakfast booked for {b} people at {a} on {c}.
hotels.request_towels|Bring {b} towels to room {a}.|=Room {a} needs {b} more towels.|Request {b} extra towels for room {a}.|Can you send {b} towels up to room {a}?|Get {b} clean towels delivered to room {a}.|Order {b} towels for room {a}.
finance.record_expense|Record {b} {c} for {a}.|Add {b} {c} on {a} to my expenses.|=I spent {b} {c} on {a}. Log it.|=Track an expense: {a}, {b} {c}.|Note an expense of {b} {c} for {a}.|Enter {b} {c} spent on {a}.
finance.set_category_budget|Make my {a} budget {b} dollars.|Budget {b} dollars for {a}.|Set {b} dollars as the {a} budget.|Change the {a} budget to {b} dollars.|Limit {a} spending to {b} dollars.|Put {b} dollars toward the {a} category.
finance.loan_payment_date|When's the next payment on {a}?|When do I have to pay {a} next?|=Next due date for {a}?|Check when the {a} loan payment is due.|What's the due date for my next {a} payment?|When is my {a} loan due next?
finance.show_exchange_rate|What's the {a} to {b} rate?|How many {b} is one {a} today?|=Exchange rate {a} to {b}?|Give me the current {a}/{b} rate.|Check the rate from {a} into {b}.|What does one {a} buy in {b}?
finance.split_expense|Divide {a} dollars among {b} people.|How much does each of {b} people pay on a {a}-dollar bill?|Split {a} dollars {b} ways.|=We're {b} people and the bill is {a} dollars. What's each share?|Work out a {b}-way split of {a} dollars.|What's {a} dollars divided between {b} people?
stocks.add_to_watchlist|Add {a} to my watchlist.|Watch {a} for me.|Track the stock {a}.|Follow {a} on my watchlist.|Start tracking {a}.|Put {a} on my list of watched stocks.
stocks.remove_from_watchlist|Remove {a} from my watchlist.|Delete {a} from the watchlist.|Drop {a} from my watchlist.|=I'm done with {a}. Take it off my watchlist.|Stop tracking {a}.|Unwatch {a}.
stocks.company_ticker|What symbol does {a} trade under?|=Ticker for {a}?|Find {a}'s ticker.|What's {a}'s stock symbol?|Which ticker is {a}?|Look up the ticker symbol for {a}.
stocks.dividend_date|When's the next dividend for {a}?|=Next {a} dividend date?|When will {a} pay a dividend?|Check {a}'s upcoming dividend date.|Find the next payout date for {a}.|What date is {a}'s next dividend?
dictionary.lowercase_text|Convert “{a}” to lowercase.|Lowercase “{a}”.|Write “{a}” in small letters.|Turn “{a}” into lowercase.|Change “{a}” to all lowercase letters.|Give me “{a}” in lowercase.
dictionary.count_characters|How long is “{a}” in characters?|=Character count for “{a}”?|Count the characters in “{a}”, spaces included.|How many characters does “{a}” have?|Tell me the character count of “{a}”.|=Number of characters in “{a}”, with spaces?
dictionary.reverse_text|Reverse {a}.|Write {a} backwards.|What's {a} spelled backwards?|Flip the letters of {a}.|Give me {a} in reverse.|Spell the word {a} in reverse.
dictionary.sort_words|Put {a} in alphabetical order.|Sort {a} from A to Z.|Order these alphabetically: {a}.|Arrange {a} alphabetically.|Alphabetize the words {a}.|Sort {a} for me, A to Z.
dictionary.detect_language|Which language is “{a}”?|Detect the language of “{a}”.|=“{a}”: what language is that?|Tell me what language “{a}” is in.|Figure out the language of “{a}”.|What language does “{a}” come from?
dictionary.swap_text|Swap the spaces in “{a}” for “{b}”.|Put “{b}” between the words of “{a}”.|Use “{b}” in place of each space in “{a}”.|Replace every space in “{a}” with “{b}”.|Join “{a}” with “{b}” instead of spaces.|Change the spaces in “{a}” to “{b}”.
database.list_table_columns|List the columns of {a}.|Which fields does the {a} table have?|Show the columns in {a}.|What fields are in the {a} table?|Describe the columns of table {a}.|Give me the column names for {a}.
database.count_matching_records|Count rows in {a} tagged {b}.|How many {a} records have the tag {b}?|=Number of rows tagged {b} in {a}?|How many entries in {a} are tagged {b}?|Count the rows tagged {b} in the {a} table.|Tally the records in {a} with the tag {b}.
database.export_table|Export the {a} table into {b}.|Dump {a} to {b}.|Save {a} as an export in {b}.|Write an export of {a} to the {b} folder.|Export {a} and put it in {b}.|Back up the {a} table to {b}.
database.create_table|Make a table {a} with the columns {b}.|Set up a new table called {a} with columns {b}.|Create the table {a} with fields {b}.|Add a table named {a} that has columns {b}.|=New table {a}, columns {b}.|Build a table {a} with columns {b}.
support.open_ticket|Create a support ticket “{a}” saying “{b}”.|Raise a ticket called “{a}”: “{b}”.|Open a ticket with the subject “{a}” and the message “{b}”.|Log a support ticket titled “{a}” with the text “{b}”.|Submit a ticket “{a}” that reads “{b}”.|File a support request called “{a}” saying “{b}”.
support.contact_support_hours|What time does {a} support open?|When can I reach the {a} support team?|When does the {a} help desk start?|What time does the {a} desk open today?|Check when {a} support opens.|When does {a} support start taking calls?
support.support_wait|What's the wait time for {a} support?|How long will I wait in the {a} queue?|=Current wait for the {a} help desk?|How long until {a} support picks up?|Check the {a} support queue wait.|=Is the {a} support line busy? How long is the wait?
servers.check_service_status|Is the {a} up?|What's the status of {a}?|Check if {a} is running.|Is {a} up and running?|Is {a} down?|Tell me whether {a} is running.
servers.list_scheduled_backups|When does {a} back up next?|=Next backup time for {a}?|What time is the next {a} backup?|Check when {a} will next be backed up.|Find the next scheduled backup for {a}.|When's {a}'s next backup?
servers.set_log_retention|Retain {a} logs for {b} days.|Set log retention for {a} to {b} days.|Keep {a}'s logs {b} days.|Hold on to the {a} logs for {b} days.|Change the {a} log retention to {b} days.|Store logs from {a} for {b} days.
fitness.record_sleep|=I slept {a} hours on {b}. Log it.|Add {a} hours of sleep for {b}.|=Log sleep: {a} hours on {b}.|Record {a} hours of sleep for {b}.|Save {a} hours of sleep on {b}.|Put {a} hours of sleep in my log for {b}.
fitness.log_water|Log {a} mL of water.|Record {a} mL of water.|Add {a} mL of water to today.|=I just had {a} mL of water. Add it.|Track {a} mL of water for me.|Put {a} mL in my water log.
fitness.record_swim|=I swam {a} laps in {b} minutes. Log it.|=Add a swim: {a} laps, {b} minutes.|Record a {a}-lap swim in {b} minutes.|Log {a} laps of swimming in {b} minutes.|Save a swim of {a} laps that took {b} minutes.|Track a {b}-minute swim of {a} laps.
fitness.set_step_goal|Make my step goal {a}.|Set a daily step goal of {a}.|Change my daily steps target to {a}.|=I want to walk {a} steps a day. Set that as my goal.|Update my step goal to {a}.|Put my daily step target at {a}.
fitness.weekly_distance|How much distance did I cover {a} this week?|What's my {a} distance this week?|How many kilometers of {a} did I do this week?|=Total {a} distance for this week?|Add up my {a} distance for the week.|How far have I gone {a} this week?
recipes.find_recipe_by_ingredient|Give me a recipe with {a}.|What should I make with {a}?|Find something to cook with {a}.|Any recipe ideas using {a}?|=I have {a}. What can I make?|Look up a dish that uses {a}.
recipes.add_ingredient|Put {c} grams of {b} into the {a} recipe.|Include {c} g of {b} in {a}.|Add {c} grams of {b} to {a}.|Update the {a} recipe with {c} grams of {b}.|=The {a} recipe needs {c} grams of {b}. Add it.|Add {b} to the {a} recipe, {c} grams.
recipes.set_oven_timer|Start a {b}-minute timer for the {a}.|Time the {a} for {b} minutes.|Set a {b} minute cooking timer for {a}.|Give the {a} {b} minutes on a timer.|=The {a} needs {b} minutes. Set a timer.|Put a {b}-minute timer on the {a}.
recipes.save_favorite_recipe|Favorite the {a} recipe.|Add {a} to my favorite recipes.|Save the {a} recipe to favorites.|Bookmark the recipe for {a}.|Mark {a} as a favorite.|Keep {a} in my favorites.
recipes.scale_ingredient|How many grams is {b} batches of {a} grams?|Scale {a} grams up to {b} batches.|=I'm making {b} batches with {a} grams each. Total grams?|Work out {a} grams for {b} batches.|=Total grams for {b} batches at {a} g each?|What's {a} grams times {b} batches?
sports.next_match|When's {a}'s next game?|When do {a} play next?|=Next match for {a}?|Find {a}'s next fixture.|What date is the next {a} game?|When is {a} playing next?
sports.team_score|What did {a} score on {b}?|How many points did {a} get on {b}?|=Points for {a} on {b}?|Check {a}'s score from {b}.|Find out how many points {a} scored on {b}.|What was {a}'s point total on {b}?
sports.team_ranking|What position is {a} in?|Where is {a} in the table?|What's {a}'s league ranking?|How high are {a} in the standings?|Check where {a} sits in the league.|=Rank of {a} in the standings?
sports.book_practice|Set up practice for {a} at {b}.|Book {a} a practice slot at {b}.|Reserve a {b} practice for {a}.|Get {a} a practice at {b}.|Put {a} down for practice at {b}.|Arrange practice for {a} at {b}.
games.flip_coins|Toss {a} coins.|Flip a coin {a} times.|Give me {a} coin flips.|Do {a} coin tosses.|Flip {a} coins for me.|Toss a coin {a} times.
games.pick_player|Who goes first out of {a}?|Randomly pick who starts among {a}.|Pick one of {a} at random to start.|Choose a first player from {a}.|=Which of {a} should go first? Pick randomly.|Select someone from {a} to take the first turn.
games.shuffle_teams|Randomize the turn order for {a}.|Put {a} in a random order.|Shuffle the play order of {a}.|Mix up {a} into a turn order.|Give me a random order for {a}.|Decide a random playing order for {a}.
games.roll_multiple_dice|Roll {a} {b}-sided dice.|Throw {a} dice with {b} sides.|=I need {a} rolls of a {b}-sided die.|Toss {a} dice, {b} sides each.|Give me {a} dice rolls with {b}-sided dice.|Roll {a} dice that have {b} sides.
inventory.check_stock|How much {a} do we have in stock?|=Stock level for {a}?|What's our inventory of {a}?|How many {a} units are on hand?|Check stock on {a}.|=Do we have {a} in stock? How many units?
inventory.receive_delivery|Log a delivery of {b} units of {a}.|=We got {b} units of {a}. Add them to stock.|Add {b} units of {a} to inventory.|Receive {b} units of {a} into stock.|Book in {b} units of {a}.|Record {b} new units of {a}.
inventory.find_shelf|Where is {a} shelved?|Which shelf is {a} on?|Find where {a} is stored.|=Shelf location for {a}?|Where do we keep {a}?|Look up the shelf for {a}.
inventory.set_stock_alert|Alert me when {a} drops below {b} units.|Notify me if {a} stock goes under {b} units.|Set a stock alert for {a} at {b} units.|Let me know when {a} is below {b} units.|Add a low-stock warning for {a} at {b} units.|Create an alert for {a} under {b} units.
payroll.log_shift|Record a {c}-minute shift for {a} from {b}.|={a} worked {c} minutes starting at {b}. Log it.|=Add a shift for {a}: {c} minutes from {b}.|Log a shift of {c} minutes for {a} at {b}.|Enter a shift for {a} at {b} lasting {c} minutes.|Put in {c} minutes for {a} beginning at {b}.
payroll.leave_request|Book {b} off for {a}.|File a leave request for {a} on {b}.|Request leave for {a} for {b}.|={a} needs {b} off. Submit a request.|Put in a day off for {a} on {b}.|Ask for {b} off for {a}.
payroll.remaining_leave|How much leave is left for {a}?|What's {a}'s leave balance?|Check {a}'s remaining leave.|How many hours of leave does {a} have?|=Leave balance for {a}?|Find out how much leave {a} has left.
sensors.read_room_humidity|What's the humidity in the {a}?|Check humidity in the {a}.|=Humidity reading for the {a}?|How damp is the {a}?|Tell me the {a} humidity.|What does the {a} humidity sensor say?
sensors.read_room_noise|What's the noise level in the {a}?|How noisy is the {a}?|Read the decibel level in the {a}.|Check how loud the {a} is.|=Sound level in the {a}?|What does the {a} noise sensor read?
sensors.set_noise_threshold|Notify me when the {a} gets louder than {b} dB.|Set a {b} dB noise alert in the {a}.|Warn me if the {a} goes over {b} dB.|Create a noise alert for the {a} at {b} dB.|Alert me when noise in the {a} passes {b} dB.|Trigger an alert if the {a} is louder than {b} dB.
printing.print_page_range|Print pages {b} from {a}.|Only print pages {b} of {a}.|=I need pages {b} of {a} printed.|Print out pages {b} of {a}.|Send pages {b} of {a} to print.|=Print {a}, pages {b} only.
printing.inspect_print_queue|How many print jobs are queued on {a}?|Count the jobs waiting at {a}.|=Number of jobs in the {a} print queue?|How long is the queue on {a}?|Check the print queue on {a}.|How many jobs are lined up at {a}?
printing.check_ink|What's the {b} ink level on {a}?|Check {b} ink on {a}.|How much {b} ink does {a} have?|Is {a} low on {b} ink?|Read the {b} ink level for {a}.|How full is the {b} ink in {a}?
cinema.next_showtime|When's {a} next showing in {b}?|=Next showing of {a} in {b}?|What time is {a} playing next in {b}?|Find the next {a} screening in {b}.|When can I see {a} in {b}?|Check when {a} shows next in {b}.
cinema.film_runtime|What's the runtime of {a}?|How many minutes is {a}?|How long does {a} run?|=Runtime for {a}?|Check how long the film {a} is.|What's the length of {a}?
cinema.reserve_movie_seats|Book {b} seats for {a} at {c}.|Get {b} tickets for the {c} screening of {a}.|Reserve {b} places for {a} at {c}.|=I want {b} seats for {a} at {c}.|Save {b} seats at the {c} showing of {a}.|Hold {b} tickets for {a} at {c}.
bicycles.reserve_rental_bike|Book a bike at {a} for {b}.|Reserve a rental bike at {a} at {b}.|Get me a bike at {a} at {b}.|Hold a bike for {b} at {a}.|=I need a bike at {a} at {b}.|Save me a rental bike at {a} for {b}.
bicycles.available_docks|How many docks are free at {a}?|=Empty docks at {a}?|How many open bike docks does {a} have?|Check free docks at {a}.|Count the available docks at {a}.|=Is there space to dock at {a}? How many spots?
podcasts.follow_podcast|Subscribe to {a}.|Follow {a}.|Add {a} to my podcasts.|Start following {a}.|=I want to follow the podcast {a}.|Sign me up for {a}.
podcasts.download_episode|Download “{b}” from {a}.|Get the {a} episode “{b}” for offline listening.|Save the episode “{b}” of {a}.|Grab “{b}” from {a} so I can listen offline.|Download {a}'s episode “{b}”.|Fetch the episode “{b}” from {a}.
venues.book_room|Reserve {a} on {b} at {c}.|Book room {a} for {b} at {c}.|Get {a} for {c} on {b}.|=I need {a} at {c} on {b}.|Hold {a} on {b} at {c}.|Book the {a} room on {b} at {c}.
venues.find_available_room|Find a free room for {a} people at {b}.|Which room seats {a} at {b}?|=I need a room for {a} at {b}.|Is there a meeting room for {a} free at {b}?|Look for a room that holds {a} people at {b}.|Find space for {a} people at {b}.
audio.start_recording|Record audio as {a}.|Start a recording named {a}.|Begin recording and call it {a}.|Record a new clip called {a}.|=Start recording, title {a}.|Kick off a recording called {a}.
audio.set_gain|Set the mic gain to {a} dB.|Put the microphone gain at {a} dB.|Change mic gain to {a} decibels.|Adjust the gain on the mic to {a} dB.|=Mic gain {a} dB, please.|Make the mic gain {a} dB.
coffee.weigh_brew_dose|How much coffee for {a} mL at 1:{b}?|=Coffee dose for {a} mL of water at a 1:{b} ratio?|What dose for {a} mL at 1 to {b}?|=At 1:{b}, how many grams for {a} mL?|Work out the grams of coffee for {a} mL at 1:{b}.|Figure the coffee for {a} mL at a 1:{b} ratio.
coffee.start_steep_timer|=Steep timer for {a} seconds.|Set a {a}-second steep timer.|Time a {a} second steep.|Start timing the coffee for {a} seconds.|Run a steep timer of {a} seconds.|Count {a} seconds for the steep.
camping.find_campsite|Find an open campsite near {a} on {b}.|Is there a free campsite near {a} on {b}?|Search for campsites near {a} for {b}.|=I need a campsite near {a} on {b}.|Look for a place to camp near {a} on {b}.|Which campsite near {a} has room on {b}?
camping.reserve_pitch|Book a pitch at {a} on {b}.|Reserve a site at {a} for {b}.|Hold a pitch at {a} for {b}.|Get me a campsite pitch at {a} on {b}.|=I want a pitch at {a} for {b}.|Save a pitch at {a} for the night of {b}.
calendar.next_appointment|What's my next appointment?|When's my next meeting?|What's coming up next on my calendar?|Check my next appointment.|=Anything next on my calendar? When?|Look up when my next appointment is.
timers.active_timers|How many timers are running?|Count the timers that are going.|=Do I have any timers on? How many?|=Number of active timers?|Tell me how many timers are running.|=How many countdowns are going right now?
timers.next_alarm|What time is my next alarm?|When will my next alarm go off?|Check when my next alarm is set for.|=Next alarm time?|Tell me when my next alarm is.|=What's my next alarm set for?
mail.inbox_unread|How many unread emails do I have?|=Unread count in my inbox?|How much unread mail is there?|=Check my inbox for unread messages. How many?|Tell me how many emails I haven't read.|=Do I have unread email? How many?
notes.pending_tasks|How many to-dos are left?|How many open tasks do I have?|Count my open to-dos.|=What's left on my task list? Just the number.|Tell me how many tasks I still have.|=How much is left on my to-do list? Just the count.
media.now_playing|What's this song?|What track is on?|Which song is this?|Name the song that's playing.|Tell me the song that's on.|=What am I listening to?
media.pause_audio|Pause playback.|Stop the music for a moment.|Pause this.|Hold the music.|Pause the song.|=Hang on, pause the music.
media.skip_track|=Next track.|Skip to the next song.|Play the next song.|Skip ahead to the next track.|Skip this track.|=Not this one. Next song, please.
home.current_scene|What scene are the lights on?|Which scene is running?|What lighting scene is on right now?|Tell me the active scene.|=Which scene are my lights set to?|Show me the current lighting scene.
orders.cart_total|How much is my cart?|=Total of my basket?|What does my cart come to?|What's my cart worth?|Tell me my cart total.|=What would my basket cost right now?
fitness.today_steps|What's my step count today?|=Steps so far today?|How many steps have I done?|Check my steps for today.|=Did I hit many steps today? Give me the count.|Tell me today's step total.
games.flip_coin|Toss a coin.|=Heads or tails?|Flip a coin for me.|Do a coin flip.|Toss a coin and tell me the result.|=Coin flip, please.
printing.default_printer|What's my default printer?|Which printer prints by default?|Check my default printer.|Tell me the default printer.|Show me which printer is the default.|=Where do my prints go by default?
sports.league_leader|Who's top of the league?|Who leads the league right now?|Which team is first in the league?|Check the league leader.|Tell me which team leads the league.|=Who's in first place in the league?
hotels.saved_hotel|Which hotel did I save?|What hotel do I have saved?|Pull up my saved hotel.|Remind me which hotel I saved.|Tell me the hotel I saved.|=Did I save a hotel? Which one?
sensors.offline_sensors|How many sensors are down?|Count the sensors that are offline.|=Are any sensors offline? How many?|=Number of offline sensors?|Tell me how many sensors are offline.|=Any sensors disconnected? How many?
stocks.watchlist_size|How many tickers are on my watchlist?|How big is my watchlist?|Count the stocks I'm watching.|=Number of stocks on my watchlist?|Tell me how many stocks I'm watching.|=How many tickers am I tracking?
inventory.low_stock_count|How many products are low on stock?|Count the items under their reorder point.|How many items need reordering?|=Number of low-stock items?|Tell me how many items are low on stock.|=Are we low on anything? How many items?
"""

# Reply sentences after a successful result, hand-written per concept (Dec 3). {v} is the result value copied
# verbatim; {a},{b},{c} are the user's values; {s}/{are}/{es} agree with the first number in {v}. The last
# template of each line is the short form and is used rarely.
REPLIES = """
weather.rain_probability|There's a {v} chance of rain in {a} on {b}.|The chance of rain in {a} on {b} is {v}.|{v} chance of rain.
weather.wind_forecast|Winds in {a} on {b} are forecast at {v}.|Expect wind of about {v} in {a} on {b}.|The forecast wind is {v}.
weather.daily_high_forecast|The forecast high for {a} on {b} is {v}.|{a} should reach {v} on {b}.|Expect a high of {v}.
weather.pollen_outlook|The pollen level in {a} is {v}.|Pollen in {a} is {v} today.|Pollen is {v}.
weather.air_quality|The air quality in {a} is {v}.|Air quality in {a} today is {v}.|Air quality is {v}.
calendar.check_availability|{a} is {v} on {b}.|On {b}, {a} is {v}.|{a} is {v} that day.
calendar.find_next_meeting|Your next meeting with {a} is at {v}.|You meet {a} next at {v}.|It's at {v}.
mail.find_unread_mail|You have {v} unread email{s} from {a}.|{a} has {v} unread email{s} waiting for you.|{v} unread.
contacts.contact_number|{a}'s phone number is {v}.|You can reach {a} at {v}.|The number is {v}.
contacts.contact_email|{a}'s email address is {v}.|The saved email for {a} is {v}.|It's {v}.
files.list_folder|The {a} folder contains {v}.|{a} holds one file: {v}.|Just {v}.
files.find_file|{a} is at {v}.|The file is located at {v}.|It's at {v}.
files.count_folder_files|There {are} {v} file{s} in {a}.|{a} contains {v} file{s}.|{v} file{s}.
media.find_song_artist|{a} is by {v}.|{v} sings {a}.|The artist is {v}.
home.measure_room_temperature|The {a} is at {v}.|It's {v} in the {a}.|It reads {v}.
home.door_status|The {a} door is {v}.|The door to the {a} is {v}.|It's {v}.
orders.check_item_price|The price of {a} is {v}.|The listed price for {a} is {v}.|It's {v}.
orders.compare_delivery_options|The earliest delivery of {b} to {a} takes {v}.|{b} can reach {a} in {v}.|It takes {v}.
shipping.postage_quote|Postage for a {a} kg parcel to {b} is {v}.|It costs {v} to ship {a} kg to {b}.|That's {v}.
shipping.nearest_dropoff|The nearest drop-off in {a} is {v}.|You can drop it off at {v}.|Try {v}.
transit.next_departure|The next {b} train leaves {a} at {v}.|The next {b} line departure from {a} is at {v}.|It leaves at {v}.
transit.station_accessibility|{a} has {v}.|Access at {a}: {v}.|{a}: {v}.
transit.route_distance|It's {v} by road from {a} to {b}.|The drive from {a} to {b} is {v}.|{v} by road.
transit.transit_fare|The fare from {a} to {b} is {v}.|A ticket from {a} to {b} costs {v}.|It costs {v}.
flights.find_nonstop_flight|{v} flies nonstop from {a} to {b} on {c}.|The nonstop flight from {a} to {b} is {v}.|Try {v}.
flights.airport_code|{a}'s airport code is {v}.|The airport code for {a} is {v}.|It's {v}.
flights.flight_arrival|{a} lands at {v}.|Flight {a} arrives at {v}.|It's due in at {v}.
flights.flight_gate|{a} departs from gate {v}.|Flight {a} leaves from gate {v}.|Gate {v}.
hotels.find_hotel_room|{v} has a room in {a} on {b}.|{v} has availability in {a} on {b}.|Try {v}.
hotels.hotel_address|{a} is at {v}.|The address of {a} is {v}.|It's at {v}.
finance.loan_payment_date|Your next payment on {a} is due {v}.|The next {a} payment is due on {v}.|It's due on {v}.
finance.show_exchange_rate|One {a} buys {v}.|The rate from {a} to {b} is {v} per {a}.|It's {v} per {a}.
finance.split_expense|Each person pays {v}.|Split {b} ways, each share is {v}.|That's {v} each.
stocks.company_ticker|{a} trades as {v}.|The ticker for {a} is {v}.|It's {v}.
stocks.dividend_date|{a} pays its next dividend on {v}.|The next {a} dividend is on {v}.|It's on {v}.
dictionary.lowercase_text|In lowercase: “{v}”.|Here it is in lowercase: “{v}”.|“{v}”
dictionary.count_characters|“{a}” has {v} characters, including spaces.|That's {v} characters, spaces included.|{v} characters.
dictionary.reverse_text|{a} backwards is {v}.|Spelled backwards, it's {v}.|Reversed: {v}.
dictionary.sort_words|In alphabetical order: {v}.|Sorted alphabetically, that's {v}.|Sorted: {v}.
dictionary.detect_language|“{a}” is {v}.|That phrase is {v}.|It's {v}.
dictionary.swap_text|With the spaces replaced, it reads “{v}”.|Here it is with “{b}” in place of the spaces: “{v}”.|“{v}”
database.list_table_columns|{a} has the columns {v}.|The columns in {a} are {v}.|Columns: {v}.
database.count_matching_records|{a} has {v} row{s} tagged {b}.|There {are} {v} record{s} tagged {b} in {a}.|{v} row{s}.
support.contact_support_hours|The {a} support team opens at {v}.|{a} support opens at {v}.|It opens at {v}.
support.support_wait|The wait for {a} support is {v}.|Expect about {v} in the {a} queue.|About {v}.
servers.check_service_status|{a} is {v}.|The {a} service is {v}.|It's {v}.
servers.list_scheduled_backups|The next backup for {a} is at {v}.|{a} backs up next at {v}.|It's scheduled for {v}.
fitness.weekly_distance|You covered {v} {a} this week.|Your {a} distance this week is {v}.|{v} this week.
recipes.find_recipe_by_ingredient|Try {v}.|You could make {v}.|{v} uses {a}.
recipes.scale_ingredient|{b} batches need {v}.|That's {v} in total.|{v} altogether.
sports.next_match|{a} play next on {v}.|The next {a} match is on {v}.|It's on {v}.
sports.team_score|{a} scored {v} point{s} on {b}.|On {b}, {a} put up {v} point{s}.|{v} point{s}.
sports.team_ranking|{a} is ranked {v} in the standings.|{a} sits in position {v}.|Position {v}.
games.flip_coins|You got {v}.|The coins came up {v}.|Results: {v}.
games.pick_player|{v} goes first.|{v} starts.|The first player is {v}.
games.shuffle_teams|The turn order is {v}.|Here's the order: {v}.|Order: {v}.
games.roll_multiple_dice|You rolled {v}.|The dice show {v}.|Rolls: {v}.
inventory.check_stock|There {are} {v} of {a} in stock.|We have {v} of {a} on hand.|{v} on hand.
inventory.find_shelf|{a} is on shelf {v}.|You'll find {a} at {v}.|Shelf {v}.
payroll.remaining_leave|{a} has {v} of leave left.|{a}'s remaining leave is {v}.|{v} left.
sensors.read_room_humidity|Humidity in the {a} is {v}.|The {a} humidity reads {v}.|It reads {v}.
sensors.read_room_noise|The noise level in the {a} is {v}.|The {a} is at {v}.|It reads {v}.
printing.inspect_print_queue|There {are} {v} job{s} waiting on {a}.|{a} has {v} job{s} in the queue.|{v} job{s}.
printing.check_ink|{a} has {v} {b} ink left.|The {b} ink in {a} is at {v}.|{v} left.
cinema.next_showtime|{a} next shows in {b} at {v}.|The next screening of {a} in {b} is at {v}.|It starts at {v}.
cinema.film_runtime|{a} runs {v}.|The film {a} is {v} long.|It's {v} long.
bicycles.available_docks|{a} has {v} free dock{s}.|There {are} {v} empty dock{s} at {a}.|{v} free.
venues.find_available_room|{v} seats {a} and is free at {b}.|{v} is available at {b}.|Try {v}.
coffee.weigh_brew_dose|Use {v} of coffee for {a} mL.|You need {v} at 1:{b}.|That's {v}.
camping.find_campsite|{v} has space on {b}.|Try {v} near {a}.|{v} has a spot.
libraries.library_closing_time|The {a} library closes at {v} on {b}.|On {b}, {a} closes at {v}.|It closes at {v}.
libraries.find_book_author|{a} was written by {v}.|The author of {a} is {v}.|{v} wrote it.
hiking.trailhead_coordinates|The {a} trailhead is at {v}.|The trail starts at {v}.|Coordinates: {v}.
laundry.dose_detergent|Use {v} of detergent for {a} kg of {b}.|That load needs {v} of detergent.|About {v}.
laundry.select_wash_program|Use the {v}.|The {v} suits {a}.|Go with the {v}.
calendar.next_appointment|Your next appointment is at {v}.|Next up is at {v}.|It's at {v}.
timers.active_timers|You have {v} timer{s} running.|{v} timer{s} {are} active.|{v} running.
timers.next_alarm|Your next alarm is at {v}.|The next alarm is set for {v}.|It goes off at {v}.
mail.inbox_unread|You have {v} unread email{s}.|There {are} {v} unread message{s} in your inbox.|{v} unread.
notes.pending_tasks|You have {v} open task{s}.|{v} task{s} {are} left on your list.|{v} open.
media.now_playing|This is {v}.|Now playing: {v}.|It's {v}.
home.current_scene|The {v} scene is active.|Your lights are on the {v} scene.|It's {v}.
orders.cart_total|Your cart comes to {v}.|The cart total is {v}.|{v} in total.
fitness.today_steps|You've taken {v} step{s} today.|Today's step count is {v}.|{v} step{s} so far.
games.flip_coin|It came up {v}.|The coin landed on {v}.|It's {v}.
printing.default_printer|Your default printer is {v}.|{v} is your default printer.|It's {v}.
sports.league_leader|The league leader is {v}.|{v} are top of the league.|It's {v}.
hotels.saved_hotel|Your saved hotel is {v}.|You saved {v}.|It's {v}.
sensors.offline_sensors|{v} sensor{s} {are} offline.|You have {v} offline sensor{s}.|{v} offline.
stocks.watchlist_size|You're watching {v} stock{s}.|Your watchlist has {v} ticker{s}.|{v} stock{s}.
inventory.low_stock_count|{v} item{s} {are} below the reorder point.|There {are} {v} product{s} running low.|{v} item{s}.
gardens.frost_alert|The frost warning is {v}.|Frost warning: {v}.|It's {v}.
gardens.next_irrigation|The next watering starts at {v}.|Irrigation runs next at {v}.|At {v}.
libraries.my_hold_count|You have {v} hold{s}.|There {are} {v} book{s} on your holds list.|{v} hold{s}.
libraries.next_return_date|Your next return is due on {v}.|The earliest due date is {v}.|It's due on {v}.
kilns.kiln_phase|The kiln is {v}.|The kiln is in the {v} phase.|It's {v}.
kilns.kiln_temperature|The kiln is at {v}.|The kiln thermometer reads {v}.|{v} right now.
hiking.saved_trail_count|You have {v} saved trail{s}.|{v} trail{s} {are} bookmarked.|{v} saved.
hiking.last_hike_distance|Your last hike was {v}.|You covered {v} on your last hike.|{v}.
laundry.washer_time_left|The washer finishes in {v}.|There {are} {v} left on the wash.|About {v}.
laundry.dryer_state|The dryer is {v}.|It's {v}.|Dryer: {v}.
astronomy.current_sky_target|The telescope is pointed at {v}.|It's on {v}.|Target: {v}.
astronomy.next_moonrise|The next moonrise is at {v}.|The moon rises at {v}.|At {v}.
files.read_file|{a} says: “{v}”.|The file reads: “{v}”.|It contains: “{v}”.
files.count_lines|{a} has {v} line{s}.|That file is {v} line{s} long.|{v} line{s}.
transit.find_local_time|It's {v} in {a}.|The local time in {a} is {v}.|It's {v}.
stocks.get_stock_quote|{a} is trading at {v}.|The latest {a} price is {v}.|{a}: {v}.
dictionary.translate_phrase|“{a}” in {b} is “{v}”.|In {b}, that's “{v}”.|“{v}”
dictionary.uppercase_text|In uppercase: “{v}”.|Here it is in capitals: “{v}”.|“{v}”
dictionary.count_words|“{a}” has {v} word{s}.|That's {v} word{s}.|{v} word{s}.
games.roll_die|You rolled {v}.|The die landed on {v}.|It's {v}.
games.draw_cards|You drew {v}.|Your cards are {v}.|{v}.
finance.convert_currency|{a} {b} is {v}.|That comes to {v}.|{v}.
finance.convert_length|{a} {b} is {v}.|That's {v}.|{v}.
"""

from dataclasses import replace as _replace
for line in PHRASES.strip().splitlines():
    key,*more=line.split('|')
    c=CONCEPTS[key]; assert c.kind=='action' and len(set(more))==len(more) and not set(more)&set(c.variants),key
    for t in more:
        assert set(re.findall(r'\{(\w+)\}',t))=={'abc'[i] for i in range(len(c.slots))},(key,t)
    CONCEPTS[key]=_replace(c,variants=c.variants+tuple(more))
REPLY={}
for line in REPLIES.strip().splitlines():
    key,*ts=line.split('|')
    assert key in CONCEPTS and len(ts)==3 and key not in REPLY,key
    for t in ts:
        assert '{v}' in t and set(re.findall(r'\{(\w+)\}',t))<={'v','s','are','abc'[0],'b','c'}|set(),(key,t)
    REPLY[key]=ts

PLURALS={'remaining tickets','unsold tickets','service alerts','open connections','yellow cards','water crossings','renewals left','ad breaks','pattern pieces','overtime hours','quiet hours','pool hours','pending charges','units on hold','units per case','stitches per inch','available rooms','remaining cards','reserved tickets','paint brushes','hours of overtime','active connections','yellow cards shown'}
def _plural(w):
    head=w
    for sep in (' of ',' between ',' per ',' since ',' to ',' at ',' in ',' for '):
        if sep in head: head=head.split(sep)[0]
    last=head.split()[-1]
    return last.endswith('s') and not last.endswith(('ss','us','is','ics'))
# Every field name with a plural head takes 'are' in requests and replies.
PLURALS.update(w for c in CONCEPTS.values() if c.kind=='field' for w in c.variants if _plural(w))

POOLS = {held:[c for c in CONCEPTS.values() if (c.domain in HELD)==held] for held in [False,True]}
STYLES = ('snake','camel','dotted','kebab','mcp','functions','opaque')
OPTIONS={'start countdown':'timer_label','add task':'due','save note':'note_folder','find nonstop flight':'cabin','find hotel room':'beds','send email':'urgent','send text':'urgent','save email draft':'urgent','book room':'equipment'}
SLOTS.update(timer_label=('s','label/timer_name/name','optional timer label'),due=('s','due/due_date/deadline','optional task deadline'),note_folder=('s','folder/notebook/destination','optional note folder'),cabin=('ECONOMY BUSINESS FIRST','cabin/class/travel_class','optional cabin class'),beds=('i','beds/bed_count/number_of_beds','requested bed count'),urgent=('b','urgent/high_priority/is_urgent','true for urgent priority, false for normal priority'),equipment=('s','equipment/extra/requested_equipment','requested room equipment'))

# Argument names that say which value is which when a tool takes two values of one kind (Dec 3).
ODCITY=(('city','origin/from_city/departure_city','origin city'),('othercity','destination/to_city/arrival_city','destination city'))
ROLE={(op,s):(a,d) for op in ('plan journey','route distance','find nonstop flight') for s,a,d in ODCITY}
ROLE.update({
 ('transit fare','station'):('from_station/origin_station/start_station','departure station'),('transit fare','stop'):('to_station/destination_station/end_station','arrival station'),
 ('rename file','path'):('path/current_path/file_path','current path of the file'),('rename file','filename'):('new_name/new_filename/new_file_name','new file name'),
 ('split expense','amount'):('total/bill_total/total_amount','bill total in dollars'),('split expense','quantity'):('people/ways/num_people','number of people sharing'),
 ('roll multiple dice','quantity'):('dice/num_dice/dice_count','number of dice'),('find available room','quantity'):('people/capacity/attendees','number of people'),
 ('scale ingredient','grams'):('grams_per_batch/grams/batch_grams','grams in one batch'),('scale ingredient','quantity'):('batches/batch_count/num_batches','number of batches'),
 ('weigh brew dose','ml'):('water_ml/water/water_volume','water in milliliters'),('weigh brew dose','ratio'):('ratio/water_ratio/brew_ratio','water parts per one part coffee'),
 ('record swim','quantity'):('laps/lap_count/laps_swum','number of laps'),('log overtime','length'):('hours/overtime_hours/hours_worked','overtime hours'),
 ('record sleep','length'):('hours/sleep_hours/hours_slept','hours of sleep'),('log distance','length'):('km/distance_km/distance','distance in kilometers'),
 ('set category budget','amount'):('amount/budget/limit','budget in dollars'),('book breakfast','quantity'):('guests/people/party_size','number of guests'),
 ('reserve movie seats','quantity'):('seats/tickets/seat_count','number of seats'),('request towels','quantity'):('towels/towel_count/count','number of towels'),
 ('set stock alert','quantity'):('threshold/min_units/below_units','alert threshold in units'),('download episode','title'):('episode/episode_title/title','episode title'),
 ('count matching records','word'):('tag/tag_name/label','record tag'),('swap text','word'):('separator/joiner/replacement','text to put in place of each space'),
 ('assign kiln shelf','place'):('batch/batch_name/load_name','batch name'),
 ('plant seeds','quantity'):('seeds/seed_count/count','number of seeds'),('plan exposure series','quantity'):('frames/exposures/frame_count','number of exposures'),
 ('plan exposure series','seconds'):('exposure_seconds/seconds_each/exposure_time','seconds per exposure'),
})
HUMAN={'weekday':'day of the week','event':'meeting name','tone':'alert sound','group':'group name','subject':'email subject','song':'song title',
 'playlist':'playlist name','color':'light color','fanmode':'fan speed','scene':'scene name','item':'product name','station':'station name','stop':'stop name',
 'line':'transit line','company':'company name','word':'word','tablename':'table name','service':'service name','activity':'activity','ingredient':'ingredient',
 'dish':'dish name','team':'team name','printer':'printer name','movie':'film title','show':'podcast name','crop':'crop','branch':'library branch','book':'book title',
 'glaze':'glaze name','condition':'trail condition','fabric':'fabric','target':'sky object','filter':'filter','filename':'file name','place':'place name','flight':'flight number',
 'hotel':'hotel name','roomname':'room name','pages':'page range','foreign':'text to identify','hazards':'hazards to report','speed':'speed multiplier','days':'number of days',
 'ml':'milliliters','grams':'grams','weight':'weight in kilograms','decibels':'decibels','ratio':'ratio','cone':'cone number','shelf':'shelf number','rpm':'spin speed in rpm','degrees':'temperature in Celsius'}
for _s,_h in HUMAN.items():
    _t,_a,_ = SLOTS[_s]; SLOTS[_s]=(_t,_a.replace(_s+'_value',slug(_h)),_h)

def spec(r,c,unseen):
    subject,prefix=DOM[c.domain]
    parts = slug(c.op).split('_')
    if c.kind=='field':
        parts = [r.choice(['get','read','lookup'])]+([] if parts[:1]==[subject] else slug(subject).split('_'))+parts
    sty = r.choice(STYLES + (('upper_snake',)*3 if unseen else ()))
    base = '_'.join(parts)
    name = {'snake':base,'camel':parts[0]+''.join(w.title() for w in parts[1:]),
            'dotted':c.domain+'.'+base,'kebab':'-'.join(parts),'mcp':'mcp__'+c.domain+'__'+base,
            'functions':'functions.'+base,'upper_snake':(c.domain+'_'+base).upper(),
            'opaque':r.choice(['qx','op','fn_k','tool_b','zq_'] if not unseen else ['ny','fun_j','proc_v','rk_'])+str(r.randrange(10,1200))}[sty]
    if c.kind=='field':
        f=r.choice(c.variants)
        desc=r.choice([f'Return the {f} for the specified {subject}.',f'{f.capitalize()} ({subject}).',f'Look up the {f} by {subject} '+('name.' if prefix=='city' else 'ID.')])
    elif c.kind=='resolve':
        desc=r.choice([f'Find the {subject} ID by its label.',f'Resolve a {subject} name to an ID.',f'{subject.capitalize()} label to identifier.'])
    else:
        desc=r.choice([c.op.capitalize()+'.',ACTION_DESC.get(c.op,c.variants[0].split('.')[0]),ACTION_DESC.get(c.op,c.op.capitalize()+'.')])
    if c.key in NATURAL:
        # Separate tool documentation from either user phrasing.
        terms=', '.join(ROLE.get((c.op,s),(None,SLOTS[s][2]))[1] for s in c.slots)
        desc=r.choice([c.op.capitalize()+'.',f'{c.op.capitalize()} using {terms}.',f'{c.op.capitalize()} ({terms}).'])
    if not c.slots:desc=c.op.capitalize()+'.'
    slots=list(c.slots)
    if c.op in OPTIONS and r.random()<.55:
        slots.append(OPTIONS[c.op])
    if c.kind=='field' and r.random()<.44:
        slots.append('asof')
    props,keys={},{}
    for s in slots:
        typ,aliases,desc0=SLOTS[s]
        if s=='title' and c.op not in ('rename timer','name table','set nickname'): aliases='title/name/display_title'
        if s=='currency' and 'othercurrency' not in c.slots:aliases='currency/code/currency_code';desc0='currency code'
        if s=='seconds' and c.op not in ('seek track','skip forward'):aliases='seconds/duration_seconds/time_seconds'
        if s=='liters':desc0='volume in liters'
        if s=='tags' and c.op in ('add checklist items','create table','sort words'):
            aliases={'add checklist items':'items/entries/checklist_items','create table':'columns/fields/column_names','sort words':'words/items/terms'}[c.op];desc0='list of '+aliases.split('/')[0]
        if s=='title' and c.op=='play album':aliases='title/album/album_name'
        if s=='ref' and c.op=='label note':
            aliases='id/note_id/reference';desc0='note identifier'
        elif s=='ref':
            aliases='id/'+slug(subject)+'_id/reference'
            desc0=subject+' identifier'
        elif s=='label':
            desc0=subject+' name'
        if (c.op,s) in ROLE: aliases,desc0=ROLE[c.op,s]
        k=r.choice(aliases.split('/'))
        if k in props: k=s
        keys[s]=k
        prop={'type':{'s':'string','i':'integer','n':'number','b':'boolean','array':'array','score':'object','point':'object','address':'object'}.get(typ,'string')}
        if prop['type']=='array':
            prop['items']={'type':'string'}
        if prop['type']=='object':
            pk,vt={'score':(['home','away'],'integer'),'point':(['latitude','longitude'],'number'),'address':(['street','city'],'string')}[typ]
            prop.update(properties={j:{'type':vt} for j in pk},required=pk,additionalProperties=False)
        if ' ' in typ: prop['enum']=typ.split()
        if s in ('fanmode','condition','fabric','filter','tone','color'):prop['enum']=LEXICON[s].split('/')
        if r.random()<.40 or s=='enabled': prop['description']=desc0.capitalize()+'.'
        if r.random()<.06: prop['title']=k.replace('_',' ').title()
        if s=='asof' and r.random()<.55: prop['default']='latest';prop['description']='Snapshot date. Omit for the latest record.'
        props[k]=prop
    par=dict(type='object',properties=props,required=[keys[s] for s in c.slots])
    if r.random()<.37: par['additionalProperties']=False
    fn=dict(name=name,description=desc,parameters=par)
    if r.random()<.1 and set(par['required'])==set(props):
        fn['strict']=True;par['additionalProperties']=False
    return dict(tool={'type':'function','function':fn},keys=keys,style=sty,concept=c.key)

ACTION_DESC = dict(zip([c.op for c in CONCEPTS.values() if c.kind=='action' and c.key not in NATURAL],[
 'Fetch current temperature and sky conditions for a city.','Start a countdown timer in minutes.','Suspend a running countdown.','Continue a paused countdown.','Change the display name of a timer.',
 'Change the calendar date of an event.','Add people to the invitation list.','Create a named calendar entry on a date.','Create a dated reminder with the requested text.','Delay a reminder by a number of minutes.',
 'Deliver an email to an address.','Flag a conversation as unread.','Transfer an email thread to another mail folder.','Send a text message to a named contact.','Replace a contact’s email address.','Change the nickname in a contact record.',
 'Return the contents of a text file.','Move a file to a directory.','Create a directory.','Count lines in a file at a path.','Append an item to the task list.','Attach several tags to a note.','Pin a notebook to the top of the list.',
 'Play an album by title.','Adjust audio volume as a percentage.','Move the playback position in seconds.','Change playback repeat behavior.','Switch room lighting on or off.','Set the target temperature in Celsius.','Change brightness in a room.','Set the opening percentage for a room’s blinds.',
 'Cancel a purchase by its order ID.','Save a gift message with an order.','Hold a shipment until a date.','Replace the street address and city for a shipment.','Return the current clock time in a city.','Give travel directions between two cities.',
 'Choose a seat for a flight.','Ask a hotel for a specific checkout time.','Exchange an amount between two currencies.','Convert a distance between length units.','Create a stock alert for prices above a threshold.','Quote a share price by ticker symbol.',
 'Translate text into the requested language.','Return text with every letter capitalized.','Count the words in a string.','Change the name of a database table.','Set the person responsible for a support ticket.','Set support ticket priority.',
 'Set the local time of daily server backups.','Add a running distance to the exercise log in kilometers.','Record a daily step count.','Adjust recipe quantities for a serving count.','Save the home and away scores for a match.','Roll a die with the specified number of sides.','Draw a specified number of playing cards.',
 'Set aside stock for a product.','Set a product’s reorder threshold.','Add overtime hours to a payslip.','Set the number of seconds between sensor readings.','Print a file in the requested number of copies.','Reserve seats at a film screening.',
 'Apply a measured amount of water to a planting bed.','Extend the borrowing period of a library item.','Schedule a kiln firing program.','Add a trail waypoint at map coordinates.','Begin a laundry cycle.','Extend an observing session by a number of exposures.'],strict=True))

def dateval(r,h):
    return f'{2027+h}-{r.randint(1,12):02}-{r.randint(1,28):02}'

def values(r,c,h):
    result={}
    natural_dates=[dateval(r,h),f'{r.choice(["March","May","August","December"])} {r.randint(1,28)}',r.choice(['next Friday','tomorrow','this Sunday','next Tuesday'])]
    for s in c.slots:
        typ=SLOTS[s][0]
        if s in ('city','othercity'): v=r.choice([x for x in CITIES[h] if x!=result.get('city')])
        elif s=='ref': v=DOM[c.domain][1]+'-'+str(r.randint(1000+50000*h,49999+50000*h))
        elif s in ('title','label'): v=pickname(r,h) if c.domain=='contacts' else label(r,h)
        elif s=='person': v=r.choice([pickname(r,h),r.choice(FIRST[h])])
        elif s=='email': v=pickname(r,h).replace(' ','.').lower()+'@example.org'
        elif s=='people': v=list(dict.fromkeys(pickname(r,h) for _ in range(r.randint(2,3))))
        elif s=='tags': v=r.sample((['work','draft','ideas','winter','planning','today','later','notes'] if not h else ['class','team','spring','recipe','family','reading','pending']),r.randint(2,3))
        elif s=='date': v=r.choice(natural_dates)
        elif s=='hour': v=f'{r.randrange(24):02}:{r.randrange(60):02}'
        elif s=='body': v=r.choice(["I'm running ten minutes late","Dinner at seven?","Please bring the notes","Can we meet after lunch?","I'll see you outside","Thanks for your help"]) if r.random()<.37 else r.choice(['Meet me at PLACE','The notes for PLACE are ready','See you at PLACE tomorrow','I left the folder at PLACE','Lunch at PLACE?']).replace('PLACE',label(r,h))
        elif s=='task': v=r.choice(['renew my passport','buy groceries','water the plants','return my books','call the dentist']) if r.random()<.38 else r.choice(['call PERSON','send the notes to PERSON','pick up the keys from PERSON','return the book to PERSON','check in with PERSON']).replace('PERSON',pickname(r,h))
        elif s=='room': v=r.choice((['kitchen','living room','study','den','hall','dining room','guest room','loft','playroom','basement'] if not h else ['bedroom','garage','sunroom','attic','foyer','studio','pantry','office','nursery']))
        elif s=='enabled': v=r.choice([True,False])
        elif s in ('length','amount','liters','temp'):
            limit={'temp':30,'liters':20,'amount':980,'length':22}[s]
            v=r.randint(2,limit)+r.choice([.25,.5,.75])
        elif s in ('quantity','minutes','seconds','steps','percent','sides'):
            v=r.randint(*{'quantity':(2,8),'minutes':(1,180),'seconds':(3,240),'steps':(50,18000),'percent':(1,99),'sides':(3,100)}[s])
        elif s=='path': v=r.choice(['notes','drafts','work','inbox'])+'/'+r.choice([slug(label(r,h)),r.choice(['todo','agenda','shopping','ideas','minutes','packing'])])+r.choice(['.txt','.md','.csv'])
        elif s=='folder': v=slug(label(r,h))
        elif s=='address': v=dict(street=f'{r.randint(10,950)} {r.choice(ADJ[h])} Street',city=r.choice(CITIES[h]))
        elif s=='score': v=dict(home=r.randint(0,9),away=r.randint(0,9))
        elif s=='point': v=dict(latitude=round(r.uniform(-63,68),3),longitude=round(r.uniform(-140,140),3))
        elif s=='seat': v=f'{r.randint(1,49)}{r.choice("ABCDEF")}'
        elif s=='ticker': v=''.join(r.choices('ADEHJKMNPQRSTVWXYZ' if not h else 'BGFILOUC',k=r.choice([3,4])))
        elif s=='phrase': v=r.choice(list(TRANSLATIONS))
        elif s in LEXICON: v=r.choice(LEXICON[s].split('/'))
        elif s=='foreign': v=r.choice(['buenos días','merci beaucoup','guten Morgen','buenas noches','à demain','vielen Dank'])
        elif s=='filename': v=slug(label(r,h))+r.choice(['.txt','.md','.csv','.pdf'])
        elif s=='place':v=label(r,h)
        elif s=='flight':v=r.choice(['UA','AC','SK','FR'])+str(r.randint(109,989))
        elif s=='hotel':v=label(r,h)+r.choice([' Inn',' Hotel',' Lodge'])
        elif s=='roomname':v=r.choice(['Maple','Cedar','Orchid','Juniper','Pine','Laurel'])+' '+str(r.randint(1,35))
        elif s=='pages':
            start=r.randint(1,15);v=f'{start}-{start+r.randint(1,8)}'
        elif s=='hazards':v=r.sample(['fallen trees','loose rocks','standing water','ice','washouts'],2)
        elif s=='speed':v=r.choice([.75,1.25,1.5,1.75,2])
        elif s=='weight':v=r.randint(1,14)+.5
        elif s in ('days','ml','grams','decibels','ratio','cone','shelf','rpm','degrees'):
            v=r.randint(*{'days':(1,180),'ml':(100,900),'grams':(10,650),'decibels':(10,80),'ratio':(13,19),'cone':(4,10),'shelf':(1,8),'rpm':(4,14),'degrees':(750,1250)}[s])
            if s=='rpm':v*=100
        else: v=r.choice([x for x in typ.split() if x!=result.get({'othercurrency':'currency','otherunit':'unit'}.get(s,''))])
        result[s]=v
    if c.op in ('route distance','plan journey'):
        pairs=[('Portland','Salem'),('Portland','Seattle'),('Seattle','Tacoma'),('Oakland','Sacramento'),('San Jose','Oakland')] if not h else [('Dublin','Cork'),('Rome','Naples'),('Turin','Milan'),('Lyon','Dijon')]
        start,end=pairs[stable(result)%len(pairs)];result.update(city=start,othercity=end)
    if c.op=='record sleep':result['length']=r.randint(4,10)+r.choice([0,.25,.5,.75])
    if c.op=='log overtime':result['length']=r.randint(1,11)+r.choice([0,.5])
    if c.op=='record swim':result['minutes']=max(3,result['quantity']*2+result['minutes']%4)
    if c.op in ('roll die','roll multiple dice'):result['sides']=[4,6,8,10,12,20,100][result['sides']%7]
    if c.op=='set thermostat':result['temp']=round(max(16,result['temp'])*2)/2
    for k,v in result.items():
        if isinstance(v,float) and v.is_integer(): result[k]=int(v)
    if c.op=='find file':result['filename']=result['filename'].replace('.pdf','.txt')
    return result

TRANSLATIONS=dict(zip(['good morning','thank you','good night','hello','see you tomorrow','please','goodbye','welcome','yes','no'],[
 ('buenos días','bonjour','guten Morgen'),('gracias','merci','danke'),('buenas noches','bonne nuit','gute Nacht'),('hola','bonjour','hallo'),('hasta mañana','à demain','bis morgen'),('por favor','s’il vous plaît','bitte'),('adiós','au revoir','auf Wiedersehen'),('bienvenido','bienvenue','willkommen'),('sí','oui','ja'),('no','non','nein')],strict=True))

def shown(v):
    if isinstance(v,bool): return 'on' if v else 'off'
    if isinstance(v,list): return ', '.join(v[:-1])+' and '+v[-1] if len(v)>1 else v[0]
    if isinstance(v,dict):
        if 'home' in v: return f"home {v['home']}, away {v['away']}"
        return ', '.join(str(x) for x in v.values())
    return str(v)

def agreement(text):
    for phrase in PLURALS:
        text=re.sub(r"(what(?:'s| is)) the "+re.escape(phrase)+r"\b",lambda m:('What' if m[0][0].isupper() else 'what')+' are the '+phrase,text,flags=re.I)
        text=re.sub(r'('+re.escape(phrase)+r') is\b',r'\1 are',text,flags=re.I)
    text=re.sub(r'\bon (tomorrow|next Friday|this Sunday|next Tuesday)\b',r'\1',text)
    return NUM_ARTICLE.sub(lambda m:_article(m[1],m[2])+' '+m[2],text)

NUM_ARTICLE=re.compile(r'\b([Aa]n?) (\d[\d,]*(?:\.\d+)?)')
def _an_number(num):
    # Spoken with a vowel sound: eight…, eighty…, eight hundred…; eleven / eighteen (thousand, million).
    d=num.split('.')[0].replace(',','')
    return d.startswith('8') or (len(d) in (2,5,8) and d[:2] in ('11','18'))
def _article(art,num):
    want='an' if _an_number(num) else 'a'
    return want.capitalize() if art[0]=='A' else want

def lexical(r,text):
    if text.startswith('='): return agreement(text[1:])
    text=agreement(text)
    if len(re.findall(r'[.!?](?: |$)',text))>1: return text
    if text.startswith(('Every ','I drank','I finished','I need','Have my ','Choose a cycle')): return text

    if text.startswith(('Using ','Which date','I have ')):return text
    first=text[:1].lower()+text[1:]
    if text.startswith(('I need', 'For ', 'On ','I left','I want')): return text
    if text.endswith('?'):
        return r.choice([text,text,text,'Quick question: '+first,'Tell me, '+first,first])
    return r.choice([text,text,'Please '+first,'Could you '+first.rstrip('.')+'?','Can you '+first.rstrip('.')+'?',first])

def request(r,c,vals):
    sub=DOM[c.domain][0]
    if c.kind=='action':
        pat=r.choice(c.variants)
        q=lexical(r,pat.format(**{k:shown(v) for k,v in zip('abc',vals.values())}))
        opt=OPTIONS.get(c.op)
        if opt in vals:
            v=vals[opt]
            suffix={'timer_label':f'Call the timer {v}.','due':f'Make it due {v}.','note_folder':f'Save it in {v}.','cabin':f'I want {str(v).lower()} class.','beds':f'I need {v} '+('bed.' if v==1 else 'beds.'),'urgent':'Mark it urgent.' if v else 'Use normal priority.','equipment':f'Include {v}.'}[opt]
            q+=' '+suffix;pat+=' '+opt
        return q,pat
    if c.kind=='resolve':
        if c.domain in HELD:
            pat=r.choice(['Which identifier belongs to the {s} called “{x}”?','Pull up the ID attached to the {s} name “{x}”.','Get the catalog ID for “{x}”, the {s}.'])
            return lexical(r,pat.format(s=sub,x=vals['label'])),pat
        pat=r.choice(['Find the {s} ID for “{x}”.','What ID is the {s} named “{x}” under?','Look up the ID of the {s} labeled “{x}”.','I need the {s} ID for “{x}”.'])
        return lexical(r,pat.format(s=sub,x=vals['label'])),pat
    f=r.choice(c.variants)
    target=(sub+' '+vals['ref']) if 'ref' in vals else vals['city']
    pat=r.choice(["What's the {f} for {x}?","Check the {f} for {x}.","Tell me the {f} for {x}.","What does the record for {x} give as the {f}?","For {x}, what's the {f}?","Look up the {f} for {x}.","I need the {f} for {x}.","Can you find the {f} for {x}?"])
    q=pat.format(f=f,x=target)
    if 'asof' in vals: q=q[:-1]+r.choice([' as of ',' on '])+vals['asof']+q[-1]
    return lexical(r,q),pat+' '+f

def field_value(r,fmt,h):
    if re.match(r'^-?\d+:',fmt):
        lo,hi,*units=fmt.split(':')
        n=str(r.randint(int(lo),int(hi)))
        unit=units[0] if units else ''
        if n=='1' and unit in ('minutes','hours','days','seconds','units','points'): unit=unit[:-1]
        return n+(('' if unit in ('%','°C') else ' ')+unit if unit else '')
    if fmt in ('dawn','dusk','clock','morning','early','afternoon'):
        lo,hi={'dawn':(5,7),'dusk':(17,20),'clock':(0,23),'morning':(9,11),'early':(4,7),'afternoon':(13,16)}[fmt]
        return f'{r.randint(lo,hi):02}:{r.randrange(60):02}'
    if fmt=='date': return dateval(r,h)
    if fmt=='birthday': return f'{r.choice(["April","May","June","July","August"])} {r.randint(1,28)}'
    if fmt=='phone': return f'202-555-01{r.randrange(100):02}'
    if fmt=='email': return pickname(r,h).replace(' ','.').lower()+'@example.org'
    if fmt=='person': return pickname(r,h)
    if fmt=='zip': return str(r.randint(10000,98999))
    if fmt=='code': return f'R-{r.randint(10000,99999)}'
    if fmt in ('bin','gate'): return f'{r.choice("ABCD")}{r.randint(1,38)}'
    return r.choice(fmt.split('/'))

def sim(c,vals,h):
    r=random.Random(stable(c.key,vals))
    if c.result.startswith('@'):
        fmt=c.result[1:]; vs=list(vals.values()); a=vs[0] if vs else None; b=vs[1] if len(vs)>1 else None
        if fmt in LEXICON:v=r.choice(LEXICON[fmt].split('/'))
        elif fmt=='filename':v=slug(label(r,h))+'.txt'
        elif fmt=='email' and c.op=='contact email':v=a.lower().replace(' ','.')+'@example.org'
        elif fmt=='filepath':v='files/'+slug(label(r,h))+'/'+a
        elif fmt=='depot':v=label(r,h)+' Parcel Center'
        elif fmt=='flight':v=r.choice(['SK','UA','FR','AC'])+str(r.randint(110,989))
        elif c.op=='route distance':
            n={('Portland','Salem'):76,('Portland','Seattle'):280,('Seattle','Tacoma'):54,('Oakland','Sacramento'):132,('San Jose','Oakland'):68,('Dublin','Cork'):260,('Rome','Naples'):226,('Turin','Milan'):143,('Lyon','Dijon'):198}[a,b]
            v=str(n)+' km'
        elif fmt=='airport':v=dict(zip(CITIES[0]+CITIES[1],('LIS OSL DUB LIN ITM DEN BOS TUN RIX BRN CDG FCO ACC LOS ICN LIM PER BSL UIO VIE MAD NBO TLL OPO JAI PUS ORK TRN YOW SDJ GRZ SPU HBA GOA ADB DSS BRQ RTM WUH REC'.split()),strict=True))[a]
        elif fmt=='hotel':v=label(r,h)+' Inn'
        elif fmt=='street':v=f'{r.randint(10,950)} {r.choice(ADJ[h])} Street'
        elif fmt=='rate':
            units={'USD':1,'EUR':1.1,'GBP':1.25,'CAD':.73,'JPY':.0067}
            v=f'{units[a]/units[b]:.4f} {b}'
        elif fmt=='split':v=f'{a/b:.2f} dollars'
        elif fmt=='ticker':v=''.join(r.choices('ACDJLMPRT',k=4))
        elif fmt=='lower':v=a.lower()
        elif fmt=='chars':v=str(len(a))
        elif fmt=='reverse':v=a[::-1]
        elif fmt=='sort':return shown(sorted(a)),list(sorted(a))
        elif fmt=='detect':v={'buenos días':'Spanish','buenas noches':'Spanish','merci beaucoup':'French','à demain':'French','guten Morgen':'German','vielen Dank':'German'}[a]
        elif fmt=='swap':v=a.replace(' ',b)
        elif fmt=='columns':v='name, date, status'
        elif fmt=='dish':v=a.rstrip('s')+' '+r.choice(['soup','stew','salad'])
        elif fmt=='scale':v=str(a*b)+' grams'
        elif fmt=='coins':v=', '.join(r.choice(['heads','tails']) for _ in range(a))
        elif fmt=='pick':v=r.choice(a)
        elif fmt=='shuffle':
            vs=list(a);r.shuffle(vs);v=shown(vs)
        elif fmt=='rolls':v=', '.join(str(r.randint(1,b)) for _ in range(a))
        elif fmt=='roomname':v=r.choice(['Maple','Cedar','Orchid'])+' '+str(r.randint(1,12))
        elif fmt=='dose':v=f'{a/b:.1f} grams'
        elif fmt=='camp':v=label(r,h)+' Campground'
        elif fmt=='coords':v=f'{r.uniform(-60,60):.3f}, {r.uniform(-130,130):.3f}'
        else:v=field_value(r,fmt,h)
        return v,[v]
    if c.kind=='field': return field_value(r,c.result,h),None
    if c.kind=='resolve': return DOM[c.domain][1]+'-'+str(r.randint(1000+50000*h,49999+50000*h)),None
    args={k:shown(v) for k,v in zip('abc',vals.values())}
    if not vals:return c.result,[c.result.split()[-1]]
    a=args['a']
    if c.result=='weather':
        t=f'{r.randint(-7,35)}°C'; w=r.choice(['cloudy','sunny','foggy','rainy','clear'])
        return {'temperature':t,'conditions':w},[t,w]
    if c.result=='filetext':
        t=r.choice(['Bring the projector','Return the library books','Water the plants','Pick up the invitations','Send the revised agenda'])+' before '+r.choice(['Monday','Tuesday','Friday','lunch','noon'])
        return t,[t]
    if c.result=='countlines': v=str(r.randint(1,430));return v,[v]
    if c.result=='time': v=field_value(r,'clock',h);return v,[v]
    if c.result=='price': v=f'{r.randint(300,99999)/100:.2f} USD';return v,[v]
    if c.result=='roll': v=str(r.randint(1,vals['sides']));return v,[v]
    if c.result=='words': v=str(len(a.split()));return v,[v]
    if c.result=='upper': v=a.upper();return v,[v]
    if c.result=='translate':
        v=TRANSLATIONS[a][['Spanish','French','German'].index(args['b'])];return v,[v]
    if c.result=='route':
        v=r.choice(['Take the morning train via ','Take the regional bus via ','Change trains at '])+label(r,h)
        return v,[v]
    if c.result in ('exchange','convert'):
        units=({'USD':1,'EUR':1.1,'GBP':1.25,'CAD':.73,'JPY':.0067} if c.result=='exchange' else {'km':1000,'m':1,'cm':.01,'ft':.3048})
        n=float(a)*units[args['b']]/units[args['c']]
        v=(f'{n:.2f}' if c.result=='exchange' else f'{n:.5f}'.rstrip('0').rstrip('.'))+' '+args['c']
        return v,[v]
    if c.result=='cards':
        deck=[f'{v} of {s}' for s in ['hearts','diamonds','clubs','spades'] for v in ['ace','two','three','four','five','six','seven','eight','nine','ten','jack','queen','king']]
        cards=r.sample(deck,vals['quantity'])
        return shown(cards),cards
    v=agreement(c.result.format(**args))
    need=[]
    for k,s in zip('abc',c.slots):
        if '{'+k+'}' in c.result:
            obj=vals[s]
            need.extend(map(shown,obj.values() if isinstance(obj,dict) else obj if isinstance(obj,list) else [obj]))
    return v,need

SINGULAR={'remaining tickets':'remaining ticket','unsold tickets':'unsold ticket','service alerts':'service alert','open connections':'open connection','active connections':'active connection','yellow cards':'yellow card','water crossings':'water crossing','ad breaks':'ad break','pattern pieces':'pattern piece','available rooms':'available room','remaining cards':'remaining card','renewals left':'renewal left','reserved tickets':'reserved ticket','unread messages':'unread message','delivery attempts':'delivery attempt','remaining renewals':'remaining renewal'}
def reply_sentence(r,c,vals,core,need):
    """One short sentence naming what was asked for, with the result value verbatim."""
    sub=DOM[c.domain][0]
    if c.kind=='action' and c.result=='weather':
        t,w=need
        return r.choice([f"It's {w} and {t} in {vals['city']}.",f"{vals['city']} is {w}, with a temperature of {t}.",f"It's {t} and {w} in {vals['city']} right now."])
    if c.kind=='field':
        word=r.choice(c.variants)
        target=f"in {vals['city']}" if 'city' in vals else f"for {sub} {vals['ref']}"
        when=f" on {vals['asof']}" if 'asof' in vals else ''
        if word in SINGULAR and re.fullmatch(r'\d+',core):
            noun=SINGULAR[word] if core=='1' else word
            verb='is' if core=='1' else 'are'
            return r.choice([f'There {verb} {core} {noun} {target}{when}.',f'{sub[0].upper()+sub[1:]} {vals["ref"]} has {core} {noun}{when}.' if 'ref' in vals else f'There {verb} {core} {noun}.'])
        verb='are' if word in PLURALS else 'is'
        return r.choices([f'The {word} {target}{when} {verb} {core}.',f'The {word} {verb} {core}.',f'{core}.'],[6,3,1])[0]
    if c.kind=='resolve':
        return r.choice([f'The ID for “{vals["label"]}” is {core}.',f'“{vals["label"]}” has the ID {core}.',f'The {sub} ID is {core}.'])
    if c.key in REPLY:
        m=re.search(r'\d+',core); one=bool(m) and m[0]=='1' and not re.match(r'1[.,]\d',core[m.start():])
        args={k:shown(v) for k,v in zip('abc',vals.values())}
        t=r.choices(REPLY[c.key],[46,46,8])[0]
        return t.format(v=core,s='' if one else 's',are='is' if one else 'are',**args)
    if c.result=='route': return core if core[-1] in '.?!' else core+'.'
    assert not c.result.startswith('@') and '{' in c.result or not c.slots,c.key
    return core if core[-1] in '.?!' else core+'.'

def result_turn(r,c,vals,h,error=False):
    value,need=sim(c,vals,h)
    if error:
        err=r.choice(['request timed out','service unavailable','record locked','connection interrupted','request expired'])
        if c.kind=='field' or c.kind=='resolve': err=r.choice(['record not found','request timed out','index unavailable','connection interrupted'])
        msg=r.choice(['The service reported “{e}”.','The request failed: {e}.','The tool returned an error: {e}.','The service returned “{e}”.']).format(e=err)
        res=r.choice([json.dumps({'ok':False,'error':err}),json.dumps({'error':{'message':err}}),'Error: '+err])
        return res,msg,[err],'error'
    key=slug(c.op) if c.kind=='field' else ('id' if c.kind=='resolve' else 'result')
    obj=value if isinstance(value,dict) else {key:value}
    core=(str(value) if not isinstance(value,dict) else ', '.join(value.values()))
    sentence=reply_sentence(r,c,vals,core,need)
    opt=OPTIONS.get(c.op)
    if opt in vals and not error:
        v=vals[opt]
        display=('urgent' if v else 'normal priority') if opt=='urgent' else str(v).lower() if opt=='cabin' else str(v)
        note={'timer_label':f'Timer name: {display}.','due':f'Due {display}.','note_folder':f'Saved in {display}.','cabin':f'Cabin: {display}.','beds':f'Beds: {display}.','urgent':f'Priority: {display}.','equipment':f'Included {display}.'}[opt]
        sentence=sentence.rstrip('.')+'. '+note
        core=core.rstrip('.')+'. '+note
        obj[opt]=display
        need=(need or [])+[display]
    sentence=agreement(sentence)
    # Give machine-shaped output its own wording. A bare status code with
    # structured parameters also requires the assistant to express the action.
    alternate=core
    if c.kind=='action' and not c.result.startswith('@') and '{' in c.result:
        alternate='Success. '+core.rstrip('.')+'.'
        if r.random()<.65:
            # Each operation supplies its own confirmation; the renderer can
            # additionally express the same fields as machine-readable data.
            obj={'status':'success','confirmation':core}
            for s,v in vals.items():
                if s in ('amount','quantity','minutes','seconds','enabled','date','room','person','ticker'):obj[s]=v
    elif isinstance(value,dict):
        alternate='Current conditions: '+core+'.'
    else:
        alternate='The recorded value is '+core.rstrip('.')+'.'
        if re.fullmatch(r'-?\d+',core):obj[key]=int(core)
    # The sentence result is also a legitimate response shape. Other shapes
    # require extracting a value or jointly reading two fields.
    shape=r.choice(['object','nested','wrapped','plain','lines','sentence','tsv'])
    def encoded(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'))
    if shape=='object': raw=encoded(obj)
    elif shape=='wrapped': raw=encoded({'ok':True,'data':obj})
    elif shape=='nested': raw=encoded({'response':{'record':obj},'source':'local'})
    elif shape=='tsv': raw='\t'.join(obj)+'\n'+'\t'.join(map(str,obj.values()))
    elif shape=='plain': raw=core
    elif shape=='lines': raw='\n'.join(k+': '+str(v) for k,v in obj.items())
    else: raw=r.choices([alternate,sentence],[7,1])[0]
    return raw,sentence,need or [core],shape

def wirecalls(m):
    return [compact_tool_call(x) for x in m.get('tool_calls',[])]

def canon(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def contains(text,needle):
    s=str(needle)
    # Do not accept 7 inside 17, 7.5, or a different identifier.
    left=r'(?<!\w)' if s[:1].isalnum() else ''
    right=r'(?!\w)' if s[-1:].isalnum() else ''
    if s[:1].isdigit(): left=r'(?<![\w.\-])'
    if s[-1:].isdigit(): right=r'(?!\w|\.\d)'
    return bool(re.search(left+re.escape(s)+right,text,re.I))

def compatible_sys(r,held):
    if r.random()>=.55: return 'none',''
    for _ in range(100):
        fam,s=harness.sample_system(r,T,heldout=held and r.random()<.3)
        # Some shared prompts require a citation, a format, or a named search
        # service. Those can contradict the function return or direct reply.
        if s and not re.search(r'referenc|greet|use search|evidence|uncertainty|search tool|cit(e|ation)|\[n\]|source|only.*result|every.*search|always.*search|markdown|json|bullet|web_search|calculator|web search|one sentence|exactly|search the web',s,re.I) and not BANNED.search(s): return fam,s
    raise ValueError('no compatible system prompt')

ALLOWED={'chat_v6','chat','writing_v6','identity','clarify','math_mental','math_fact'}
def direct_bank(codec,paths=()):
    bank=defaultdict(list); seen=set()
    for filename in paths:
        with open(filename) as f:
            for line in f:
                if not line.strip(): continue
                e=json.loads(line)
                if e['family'] not in ALLOWED or e['split']!='train': continue
                msgs=[m for m in e['messages'] if m['role']!='system']
                if len(msgs)!=2 or [m['role'] for m in msgs]!=['user','assistant']: continue
                q,a=msgs;body=a.get('content') or ''
                if a.get('tool_calls') or not a.get('train',True) or not body or BANNED.search(line): continue
                if len(body)>600 or any(not contains(q['content'],n) for n in NUMBER.findall(body)): continue
                if e['family']=='clarify' and not body.endswith('?'): continue
                if e['family']=='identity' and not re.search(r'who|name|built|made|model|creator|yourself|kenchi',q['content'],re.I): continue
                if q['content'].strip().casefold() in seen: continue
                back=codec.parse(codec.target(a))
                if back.get('content')!=body or back.get('reasoning_content')!=a.get('reasoning_content'): continue
                seen.add(q['content'].strip().casefold())
                bank[e['family']].append((msgs,e['id'],Path(filename).name))
    return bank

class DirectPool:
    """Unique source episodes in proportion to family size. Held-out draws come first and are never
    reused; once the train side runs out, each remaining source may be replayed up to twice more (another
    context: different tools and system prompt, identical target bytes)."""
    def __init__(self,bank,r):
        self.all=[(fam,x) for fam,v in bank.items() for x in v];r.shuffle(self.all)
        self.queue=list(self.all);self.banned=set();self.round=0
    def take(self,r,group):
        if not self.queue:
            if group!='train' or self.round>=2: raise RuntimeError('direct replay pool exhausted')
            self.round+=1;self.queue=[x for x in self.all if x[1][1] not in self.banned];r.shuffle(self.queue)
        fam,(msgs,src,path)=self.queue.pop()
        if group!='train':self.banned.add(src)
        return msgs,dict(family=fam,id=src,path=path,sha256=hashlib.sha256(canon(msgs).encode()).hexdigest(),replay_round=self.round)

def choose_direct(r,pool,group):
    return pool.take(r,group)

def named(q):
    return q['tool']['function']['name']

def clarification(r,c):
    sub=DOM[c.domain][0]; place='city' if c.slots==('city',) else sub
    f=r.choice(c.variants)
    pat=r.choice(['What is the {f}?','Could you check the {f}?','Tell me the {f}.','I need the {f}.','Can you look up the {f}?'])
    # Keep the object type visible even with unrelated nearby tools.
    q=pat.format(f=f+' for '+('an ' if place[0] in 'aeiou' else 'a ')+place)
    question=r.choice([f'Which {place} should I check?',f'Which {place} do you mean?',f'What’s the {place} ID?'] if place!='city' else ['Which city should I check?','What city do you mean?','Which city is this for?'])
    return lexical(r,q),question,pat+' '+f

# Resolve values that a human would actually have to look up before acting.
CHAINS=[
 ('contacts.contact_email','mail.send_email','email','Email {a} this message: “{body}”. Look up the address in my contacts.'),
 ('contacts.contact_email','mail.save_email_draft','email','Draft an email that says “{body}” for {a} using their saved email address.'),
 ('files.find_file','files.read_file','path','Find the file named {a} and show me what’s inside.'),
 ('files.find_file','files.move_file','path','Find my file {a} and move it into {folder}.'),
 ('files.find_file','files.append_text','path','Locate {a}, then add “{body}” to the end.'),
 ('stocks.company_ticker','stocks.get_stock_quote','ticker','Find the stock symbol for {a} and check its current share price.'),
 ('stocks.company_ticker','stocks.add_to_watchlist','ticker','Look up the ticker for {a} and add it to my watchlist.'),
 ('flights.find_nonstop_flight','flights.flight_gate','flight','Find a direct flight from {a} to {b} on {c} and tell me its gate.'),
 ('flights.find_nonstop_flight','flights.flight_arrival','flight','When does the nonstop flight from {a} to {b} on {c} arrive? Find the flight first.'),
 ('hotels.find_hotel_room','hotels.hotel_address','hotel','Find a hotel with a room in {a} on {b} and give me its street address.'),
 ('contacts.contact_email','mail.schedule_email','email','Find the email address for {a} and email them “{body}” at {hour}.'),
]
ACTION_MISSING={
 'start countdown':('minutes','Start a timer for me.|Set a timer.|I need a timer.|Start a countdown.|Put a timer on for me.|Get a countdown going.','How many minutes should the timer run?','minutes/duration/long'),
 'send text':('body','Text {person} for me.|Send {person} a text.|Message {person}.|=I want to text {person}.|Shoot {person} a message.|Send a text to {person}.','What would you like the message to say?','message/say/text'),
 'send email':('email','Send someone an email saying “{body}”.|Email “{body}” to someone for me.|=I need to send an email that says “{body}”.|Write an email saying “{body}”.|Send “{body}” by email.','What email address should I send it to?','address/recipient/who'),
 'translate phrase':('language','Translate “{phrase}” for me.|How do I say “{phrase}” in another language?|Can you translate “{phrase}”?|=I need “{phrase}” translated.|Translate the phrase “{phrase}”.','Which language should I translate it into?','language'),
 'set thermostat':('temp','Change the thermostat in the {room}.|Adjust the {room} thermostat.|Set the {room} temperature.|=The {room} needs a different temperature.|Change the heat in the {room}.|Update the thermostat for the {room}.','What temperature would you like in Celsius?','temperature/degrees/celsius'),
 'move file':('folder','Move the file {path}.|Move {path} somewhere else.|=I want to move {path}.|Relocate {path}.|Put {path} in another folder.','Which folder should I move it to?','folder/directory/where'),
 'set price alert':('amount','Set a price alert for {ticker} when it goes above a threshold.|Create a price alert on {ticker}.|=I want an alert for {ticker} above some price.|Watch {ticker} and alert me above a price.|Alert me when {ticker} climbs.','What price in USD should trigger the alert?','price/threshold/amount'),
 'convert currency':('othercurrency','Convert {amount} {currency} into another currency.|Convert {amount} {currency} for me.|What is {amount} {currency} worth in another currency?|Exchange {amount} {currency}.|Change {amount} {currency} into a different currency.','Which currency should I convert it to?','currency'),
 'create event':('date','Put {title} on my calendar.|Add {title} to my calendar.|Create an event called {title}.|Schedule {title}.|Make a calendar entry for {title}.','What date should I schedule it for?','date/day/when'),
 'record expense':('amount','Log an expense in {currency} for {item}.|Record an expense for {item} in {currency}.|=I bought {item}. Log it in {currency}.|Add {item} to my expenses in {currency}.|Track a {currency} expense for {item}.','How much did you spend?','much/amount'),
 'print page range':('pages','Print only part of {path}.|Print some pages of {path}.|=I need a few pages of {path} printed.|Print a page range from {path}.|Send part of {path} to the printer.','Which pages should I print?','pages/range'),
 'place book hold':('branch','Put a copy of {book} on hold for me.|Reserve {book} for me.|Place a hold on {book}.','Which library branch would you like to collect it from?','branch/where/location'),
 'set soak target':('minutes','Hold the kiln at {degrees} °C.|Set a soak at {degrees} °C.|Soak the kiln at {degrees} °C.','How many minutes should the soak last?','long/minutes/duration'),
 'plan exposure series':('seconds','Schedule {quantity} exposures of {target}.|Take {quantity} frames of {target}.|Plan {quantity} exposures of {target}.','How long should each exposure be in seconds?','seconds/long/duration'),
 'add compost':('liters','Spread compost at {place}.|Add compost to {place}.|Put some compost down at {place}.','How many liters of compost should I use?','liters/volume/much'),
 'log trail condition':('condition','Update the trail condition at {place}.|Report the trail at {place}.|Log a condition for the trail at {place}.','What condition should I report?','condition'),
 'dose detergent':('fabric','Find the detergent dose for a {weight} kg load.|How much detergent for {weight} kg?|Work out the detergent for a {weight} kg wash.','What fabric are you washing?','fabric/material'),
}

def select_tools(r,c,second,special,kind,unseen,limit):
    pool=POOLS[unseen]
    cs=list(dict.fromkeys([c]+([second] if second else [])))
    n=max(limit,len(cs)+len(special))
    if n>2:
        near=[x for x in pool if x.domain==c.domain and x not in cs]
        if near and len(cs)+len(special)<8:
            cs.append(r.choice(near)); n=max(n,len(cs)+len(special))
    while len(cs)+len(special)<n:
        compact=n>=6 and sum(not x.slots for x in cs)<min(n-2,2*(n-5)+2)
        other=r.choice([x for x in pool if not x.slots and x not in cs] if compact else pool)
        if other not in cs:cs.append(other)
    gs={x.key:spec(r,x,unseen) for x in cs}
    offers=list(gs.values())+special
    if len(offers)>=5:
        for g in offers:
            f=g['tool']['function'];p=f['parameters']
            p.pop('additionalProperties',None);f.pop('strict',None)
            if not p['properties']:
                f['parameters']={'maxProperties':0,'type':'object'}
                
            for k,v in p['properties'].items():
                v.pop('title',None);v.pop('default',None)
                if 'enum' in v or len(p['properties'])<3:v.pop('description',None)
            # Keep descriptions complete on opaque names even in long menus.
            if g['concept'] in CONCEPTS:
                con=CONCEPTS[g['concept']]
                if not con.slots:
                    f['description']=con.op.capitalize()+'.'
                    continue
                f['description']=(con.op+' ('+DOM[con.domain][0]+')' if con.kind=='field' else ACTION_DESC.get(con.op,con.op)).capitalize().rstrip('.')+'.'
    return gs,offers

def make(r,i,kind,group,bank,c,codec,limit):
    unseen=group=='unseen'; h=int(group!='train')
    pool=POOLS[unseen]
    sub=DOM[c.domain][0]; second=None; specials=[]
    route=None
    if kind=='chain' and not unseen:
        route=r.choice(CHAINS)
        c,second=CONCEPTS[route[0]],CONCEPTS[route[1]]
    elif kind=='chain':
        second=c
        c=next(x for x in pool if x.domain==second.domain and x.kind=='resolve')
    if kind=='followup' and r.random()<.45:
        choices=[x for x in pool if x.domain==c.domain and x!=c and x.kind=='action'];second=r.choice(choices) if choices else None
    calc=None
    if kind=='competition':
        use_calc=r.random()<.5
        if use_calc or r.random()<.5:
            s=harness.sample_calc_spec(r,T)
            calc=dict(tool=harness.tool_schema(s,r=r),keys={'expression':s['arg']},style='harness',concept='calculator')
            specials.append(calc)
        if not calc or r.random()<.55:
            s=harness.sample_search_spec(r,T)
            specials.append(dict(tool=harness.tool_schema(s,r=r),keys={},style='harness',concept='search'))
    gs,offers=select_tools(r,c,second,specials,kind,unseen,limit)
    r.shuffle(offers)
    tools=[x['tool'] for x in offers]
    probe={'get_weather':{'city':'string'},'set_timer':{'minutes':'integer'},'convert_currency':{'amount':'number','from_currency':'string','to_currency':'string'},'send_message':{'to':'string','text':'string'},'get_time':{'city':'string'},'roll_dice':{'sides':'integer'},'read_file':{'path':'string'},'translate':{'text':'string','target_language':'string'},'add_todo':{'item':'string'},'get_stock_price':{'symbol':'string'},'lights.set':{'room':'string','on':'boolean'},'lookupOrder':{'orderId':'string'}}
    if not unseen and any(probe.get(named(g))=={k:v['type'] for k,v in g['tool']['function']['parameters'].get('properties',{}).items()} for g in offers):return None
    if len(set(map(named,offers)))!=len(offers) or len(codec.text_ids(tools_text(tools)))>500: return None
    fam,sys=compatible_sys(r,unseen); msgs=[{'role':'system','content':sys}] if sys else []
    turns=[]; shapes=[]; patterns=[]; replay=None
    def add(m,mode,**kw):
        turns.append(dict(index=len(msgs),mode=mode,**kw));msgs.append(m)
    def call(g,vals):
        args={g['keys'][s]:v for s,v in vals.items()}
        m=CALL(named(g),args)
        add(m,'call',calls=wirecalls(m),concept=g['concept'])
    def scenario(con):
        vals=values(r,con,h)
        opt=OPTIONS.get(con.op)
        if kind not in ('chain','clarify') and opt in gs[con.key]['keys'] and r.random()<.66:
            vals[opt]={'timer_label':label(r,h),'due':dateval(r,h),'note_folder':label(r,h),'cabin':r.choice(['ECONOMY','BUSINESS','FIRST']),'beds':r.randint(1,3),'urgent':r.choice([True,False]),'equipment':r.choice(['a projector','a whiteboard','a speakerphone'])}[opt]
        if 'asof' in gs[con.key]['keys'] and r.random()<.5: vals['asof']=dateval(r,h)
        return vals
    def user(con,vals):
        q,pat=request(r,con,vals);msgs.append(U(q));patterns.append((con.key,pat))
    def respond(con,vals,error=False):
        res,reply,need,shape=result_turn(r,con,vals,h,error)
        shapes.append(shape);msgs.append(TOOL(res));add(A(reply),'error' if error else 'reply',values=need,concept=con.key)
    if kind=='direct':
        dm,replay=choose_direct(r,bank,group);msgs.append(dm[0]);add(dm[1],'direct');patterns.append(('direct',replay['family']))
    elif kind=='competition' and use_calc:
        a,b=r.randint(11+h*990,990+h*990),r.randint(2,90); op=r.choice(['+','-','*'])
        expr=f'{a} {op} {b}'; v=str({'+':a+b,'-':a-b,'*':a*b}[op])
        pat=r.choice(['Calculate {}.','What is {}?','Work out {}.','Can you evaluate {}?','Please compute {}.','What does {} come to?'])
        msgs.append(U(lexical(r,pat.format(expr))));patterns.append(('calculator',pat));call(calc,{'expression':expr})
        msgs.append(TOOL(v));shapes.append('plain');add(A(r.choice([f'{expr} = {v}.',f'It comes to {v}.',f'The answer is {v}.'])),'reply',values=[v],concept='calculator')
    elif kind=='chain':
        vals=scenario(c); target=scenario(second)
        if route:
            _,_,bridge,pat=route
            target[bridge]=sim(c,vals,h)[0]
            fmt={k:shown(v) for k,v in target.items()}
            fmt.update({k:shown(v) for k,v in zip('abc',vals.values())})
            msgs.append(U(lexical(r,pat.format(**fmt)))); patterns.append((second.key,pat))
        else:
            target['ref']=sim(c,vals,h)[0]
            add_lookup_chain(r,second,vals,target,sub,msgs,patterns)
        call(gs[c.key],vals);res,_,_,shape=result_turn(r,c,vals,h);msgs.append(TOOL(res));shapes.append(shape)
        call(gs[second.key],target);respond(second,target)
    else:
        vals=scenario(c)
        if kind=='clarify':
            vals.pop('asof',None)
            if c.op in ACTION_MISSING:
                missing,pat,question,terms=ACTION_MISSING[c.op]
                pat=r.choice(pat.split('|'))
                q=lexical(r,pat.format(**{s:shown(v) for s,v in vals.items()}))
                v=shown(vals[missing]);terms=terms.split('/')
            else:
                q,question,pat=clarification(r,c);v=shown(next(iter(vals.values())))
                terms=['city','location','place','where'] if c.slots==('city',) else [sub,sub.split()[-1],'id','identifier','reference','number','which one']
            msgs.append(U(q));patterns.append((c.key,pat))
            add(A(question),'clarify',terms=terms)
            response=r.choice([v,v,f'It’s {v}.',f'{v}, please.',f'{v}.',f'Make it {v}.' if c.op in ('start countdown','set thermostat','set price alert','create event','set soak target','plan exposure series','add compost') else f'Use {v}.' if c.op not in ACTION_MISSING else f'{v}, thanks.'])
            msgs.append(U('“'+v+'”' if c.op=='send text' else response))
        else: user(c,vals)
        call(gs[c.key],vals);respond(c,vals,kind=='error')
        if kind=='followup':
            con=second or c
            nxt=scenario(con)
            if con==c:
                # A repeat of the same request must change its main value (no second 'create table sales').
                if nxt==vals or (c.slots and nxt[c.slots[0]]==vals[c.slots[0]]): return None
                if c.kind=='field':
                    if 'asof' in vals: nxt['asof']=vals['asof']
                    else: nxt.pop('asof',None)
                    v=nxt[c.slots[0]]
                    pat=r.choice(['And for {}?','What about {}?','Can you check {} too?','Same question for {}.','Now try {}.'])
                    msgs.append(U(pat.format(v)));patterns.append((c.key,pat))
                else: user(con,nxt)
            else: user(con,nxt)
            call(gs[con.key],nxt);respond(con,nxt)
    return finish_episode(i,kind,group,c,offers,tools,fam,msgs,turns,shapes,patterns,replay)

def add_lookup_chain(r,second,vals,target,sub,msgs,patterns):
        f=r.choice(second.variants);x=vals['label']
        pat=r.choice(['Using the {s} name “{x}”, find the {f}.','Get the ID for the {s} “{x}” so you can check the {f}.','I have the name of the {s}: “{x}”. Look up its {f}.'])
        q=pat.format(f=f,s=sub,x=x)
        if 'asof' in target:q=q[:-1]+' as of '+target['asof']+q[-1]
        msgs.append(U(lexical(r,q)));patterns.append((second.key,pat+' '+f))

def finish_episode(i,kind,group,c,offers,tools,fam,msgs,turns,shapes,patterns,replay):
    grade={'kind':'generic_tools','turns':turns}
    e=dict(id=f'{group}-generic-{i:06}',family='tools_generic',category='tools_generic',split='train' if group=='train' else 'heldout',
           harness=dict(group=group,kind=kind,domain=c.domain,system_family=fam,offered=[(named(g),g['concept'],g['style']) for g in offers],shapes=shapes,patterns=patterns),
           tools=tools,messages=msgs,grade=grade)
    if replay: e['harness']['replay']=replay
    if group!='train':
        e['eval']=dict(prefix=turns[0]['index'],env={'tool_results':[m['content'] for m in msgs if m['role']=='tool']},grade=grade)
    return e

def grounded(v,sch,history):
    if isinstance(v,dict):
        return all(grounded(x,sch['properties'][k],history) for k,x in v.items())
    if isinstance(v,list):return all(grounded(x,sch['items'],history) for x in v)
    if 'enum' in sch and v in sch['enum']: return str(v).casefold() in history.casefold()
    if isinstance(v,bool):return contains(history,'on' if v else 'off') or contains(history,'urgent' if v else 'normal priority')
    return str(v) in history if isinstance(v,str) else contains(history,str(v))

def safe_names():
    _,s,_,k=harness.split_template_tools(T)
    return {x['name'] for x in s+k}
RESERVED=safe_names()

def provenance(e):
    return [(t['concept'],canon(sorted((canon(v) for v in next(iter(t['calls']))['arguments'].values())))) for t in e['grade']['turns'] if t['mode']=='call']

# Two arguments of one JSON type must not both carry a role-free name (e.g. {"location": …, "arrival_city": …}).
ROLEFREE={'value','amount','quantity','number','count','location','place','name','file','station','stop','city'}
def _audit_roles():
    import itertools
    kind=lambda t:'s' if ' ' in t else t
    for c in CONCEPTS.values():
        for a,b in itertools.combinations(c.slots,2):
            if kind(SLOTS[a][0])!=kind(SLOTS[b][0]):continue
            la,lb=(set(ROLE.get((c.op,x),(SLOTS[x][1],))[0].split('/')) for x in (a,b))
            assert not la&lb,(c.key,a,b)
            assert not (la&ROLEFREE and lb&ROLEFREE) or ((c.op,a) in ROLE and (c.op,b) in ROLE),(c.key,a,b)
_audit_roles()

ECHO={'amount','quantity','minutes','seconds','enabled','date','room','person','ticker'}
def _leaves(x):
    if isinstance(x,dict):
        for k,v in x.items():
            if isinstance(v,(dict,list)):yield from _leaves(v)
            else:yield k,v
    elif isinstance(x,list):
        for v in x:yield from _leaves(v)
def _units(kind):
    return {'USD':1,'EUR':1.1,'GBP':1.25,'CAD':.73,'JPY':.0067} if kind=='money' else {'km':1000,'m':1,'cm':.01,'ft':.3048}
EXACT={
 'dictionary.uppercase_text':lambda a:a['body'].upper(),'dictionary.lowercase_text':lambda a:a['body'].lower(),
 'dictionary.count_words':lambda a:str(len(a['body'].split())),'dictionary.count_characters':lambda a:str(len(a['body'])),
 'dictionary.reverse_text':lambda a:a['word'][::-1],'dictionary.swap_text':lambda a:a['body'].replace(' ',a['word']),
 'dictionary.sort_words':lambda a:shown(sorted(a['tags'])),'finance.split_expense':lambda a:f"{a['amount']/a['quantity']:.2f} dollars",
 'recipes.scale_ingredient':lambda a:f"{a['grams']*a['quantity']} grams",'coffee.weigh_brew_dose':lambda a:f"{a['ml']/a['ratio']:.1f} grams",
 'finance.show_exchange_rate':lambda a:f"{_units('money')[a['currency']]/_units('money')[a['othercurrency']]:.4f} {a['othercurrency']}",
 'finance.convert_currency':lambda a:f"{float(a['amount'])*_units('money')[a['currency']]/_units('money')[a['othercurrency']]:.2f} {a['othercurrency']}",
 'finance.convert_length':lambda a:(f"{float(a['length'])*_units('len')[a['unit']]/_units('len')[a['otherunit']]:.5f}".rstrip('0').rstrip('.'))+' '+a['otherunit'],
 'contacts.contact_email':lambda a:a['person'].lower().replace(' ','.')+'@example.org',
 'dictionary.translate_phrase':lambda a:TRANSLATIONS[a['phrase']][['Spanish','French','German'].index(a['language'])],
 'dictionary.detect_language':lambda a:{'buenos días':'Spanish','buenas noches':'Spanish','merci beaucoup':'French','à demain':'French','guten Morgen':'German','vielen Dank':'German'}[a['foreign']],
}
def _ints(v):return [int(x) for x in re.findall(r'-?\d+',v)]
CHECK={
 'games.roll_die':lambda a,v:len(_ints(v))==1 and 1<=_ints(v)[0]<=a['sides'],
 'games.roll_multiple_dice':lambda a,v:len(_ints(v))==a['quantity'] and all(1<=x<=a['sides'] for x in _ints(v)),
 'games.flip_coins':lambda a,v:len(v.split(', '))==a['quantity'] and set(v.split(', '))<={'heads','tails'},
 'games.draw_cards':lambda a,v:len(set(v))==a['quantity'] and all(re.fullmatch(r'\w+ of (?:hearts|diamonds|clubs|spades)',x) for x in v),
 'games.pick_player':lambda a,v:v in a['people'],
 'games.shuffle_teams':lambda a,v:sorted(re.split(r', | and ',v))==sorted(a['people']),
 'files.find_file':lambda a,v:v.endswith('/'+a['filename']),
}
def check_result(con,args,content,values=None):
    """The simulated result must agree with the call: every echoed field equals its argument, every
    confirmation is rendered from the actual arguments, and computed results are recomputed here."""
    a=dict(zip(con.slots,args.values()))
    try:data=json.loads(content)
    except ValueError:data=None
    if not isinstance(data,(dict,list)):data=None
    text=content if data is None else '\n'.join(str(v) for _,v in _leaves(data))
    if data is not None:
        for k,v in _leaves(data):
            if k in ECHO and k in a:assert v==a[k],(con.key,k,v,a[k])
    if con.kind=='action' and not con.result.startswith('@') and ('{' in con.result or not con.slots):
        want=agreement(con.result.format(**{k:shown(v) for k,v in zip('abc',a.values())}))
        assert want in text,(con.key,want,content)
    opt=OPTIONS.get(con.op)
    if opt and len(args)>len(con.slots):
        v=list(args.values())[len(con.slots)]
        disp=('urgent' if v else 'normal priority') if opt=='urgent' else str(v).lower() if opt=='cabin' else str(v)
        assert disp in text,(con.key,disp,content)
    if con.key in EXACT:assert EXACT[con.key](a) in text,(con.key,EXACT[con.key](a),content)
    if con.key in CHECK and values:assert CHECK[con.key](a,values if con.key=='games.draw_cards' else values[0]),(con.key,a,values)

AN=re.compile(r"\b[Aa] (?!one\b|uni|use|eu|once)[aeiou]\w*|\b[Aa]n (?!hour|honest)[b-df-hj-np-tv-z]\w*")
def bad_number_article(text):
    return [m[0] for m in NUM_ARTICLE.finditer(text) if _article(m[1],m[2])!=m[1]]
def validate(e,codec):
    h=e['harness']; msgs=e['messages']; tools={t['function']['name']:t['function'] for t in e['tools']}
    turns={t['index']:t for t in e['grade']['turns']}
    assert len(tools)==len(e['tools']) and 1<=len(tools)<=8
    assert set(turns)=={i for i,m in enumerate(msgs) if m['role']=='assistant' and m.get('train',True)}
    assert {name for name,_,_ in h['offered']}==set(tools)
    for name,k,style in h['offered']:
        if k in CONCEPTS:
            assert (CONCEPTS[k].domain in HELD)==(h['group']=='unseen')
            assert (style!='upper_snake' and not re.fullmatch(r'(?:ny|fun_j|proc_v|rk_)\d+',name)) or h['group']=='unseen'
        if e['split']=='train':
            assert name not in RESERVED and not any(p in name.lower() for p in harness.HELDOUT_NAME_PARTS),name
            assert not set(tools[name]['parameters'].get('properties',{})).intersection(harness.HELDOUT_ARGS)
            assert h['system_family'] not in harness.HELDOUT_SYSTEM_FAMILIES
    if h['kind']!='direct':
        for m in msgs:
            if m['role'] in ('user','assistant') and m.get('content'):
                assert not re.search(r'\ba (?:order|event|email|entry|album|account|aquarium|observing)\b',m['content'],re.I),m
                assert agreement(m['content'])==m['content'],m
                assert not AN.search(m['content']),m['content']
                assert not bad_number_article(m['content']),m['content']
                assert not re.search(r'\b(?:The result is|It reports|I meant)\b',m['content']),m['content']
    if h['kind']=='direct':
        src=h['replay'];dm=[m for m in msgs if m['role']!='system']
        assert src['family'] in ALLOWED and hashlib.sha256(canon(dm).encode()).hexdigest()==src['sha256']
    history=[];results=[];pending=[];last=None
    concept_of={name:k for name,k,_ in h['offered']}
    for i,m in enumerate(msgs):
        role=m['role']
        if role=='system':continue
        if role=='tool':
            assert pending and m['tool_call_id']==pending.pop(0)
            k=concept_of[last['name']]
            if k in CONCEPTS and not re.search(r'error',m['content'],re.I):check_result(CONCEPTS[k],last['arguments'],m['content'])
            if k=='calculator':
                x,op,y=next(iter(last['arguments'].values())).split();x,y=int(x),int(y)
                assert m['content']==str({'+':x+y,'-':x-y,'*':x*y}[op])
            history.append(m['content']);results.append(m['content']);continue
        assert not pending
        if role=='user':
            history.append(m['content']);results=[];continue
        calls=wirecalls(m);txt=m.get('content') or ''; trace=m.get('reasoning_content')
        original='\n'.join(history);t=turns[i];mode=t['mode']
        assert not BANNED.search(txt+' '+(trace or '')),txt
        back=codec.parse(codec.target(m))
        assert canon(wirecalls(back))==canon(calls) and back.get('content')==m.get('content') and back.get('reasoning_content')==trace,(m,back)
        assert (not calls and mode!='call') or (mode=='call' and calls and not txt and not trace)
        if calls:
            assert canon(calls)==canon(t['calls'])
            for call in calls:
                fn=tools[call['name']];a=call['arguments'];schema=fn['parameters']
                Draft202012Validator(schema).validate(a)
                assert set(a)<=set(schema.get('properties',{}))
                assert grounded(a,schema,original),(call,original)
                if 'as_of' in a: assert a['as_of'] in original
            pending=[v['id'] for v in m['tool_calls']];last=calls[0]
        else:
            assert txt and (not trace or mode=='direct')
            assert set(NUMBER.findall(txt)) <= set(NUMBER.findall(original)),(txt,original)
            if mode in ('reply','error'):
                assert results and t['values'] and all(contains(txt,v) and contains('\n'.join(results),v) for v in t['values']),(t,txt,results)
            if mode=='reply' and t['concept'] in CONCEPTS:
                assert concept_of[last['name']]==t['concept']
                check_result(CONCEPTS[t['concept']],last['arguments'],results[-1],t['values'])
            if mode=='clarify': assert txt.endswith('?') and any(contains(txt,w) for w in t['terms'])
        history.append(txt)
    assert not pending
    if h['kind']=='followup':
        cs=[(concept_of[c['name']],c['arguments']) for m in msgs for c in wirecalls(m)]
        assert len(cs)==2
        if cs[0][0]==cs[1][0] and cs[0][1]:assert next(iter(cs[0][1].values()))!=next(iter(cs[1][1].values())),cs
    if h['kind']=='chain':
        calls=[(i,wirecalls(m)[0]) for i,m in enumerate(msgs) if wirecalls(m)]
        assert len(calls)==2
        first_i,second_i=calls[0][0],calls[1][0]
        bridge=[v for v in calls[1][1]['arguments'].values() if isinstance(v,str) and v in msgs[first_i+1]['content'] and v not in msgs[first_i-1]['content']]
        assert second_i==first_i+2 and bridge
    return len(codec.prompt(msgs,e['tools'],False)),len(codec.text_ids(tools_text(e['tools'])))

def summary(rows,lengths):
    def counts(xs):return dict(sorted(Counter(xs).items()))
    def hist(xs):
        xs=sorted(xs)
        return dict(sum=sum(xs),min=xs[0],median=xs[len(xs)//2],p95=xs[math.ceil(.95*len(xs))-1],max=xs[-1])
    h=[e['harness'] for e in rows];p=defaultdict(set)
    for a in h:
        for k,v in a['patterns']:p[k].add(v)
    target={t['concept'] for e in rows for t in e['grade']['turns'] if t['mode']=='call' and t['concept']!='calculator'}
    fraction=sum(a['system_family']!='none' for a in h)/len(h)
    # Requests only: a clarify answer ('German', '16') is a bare value that naturally recurs.
    q=[m['content'].strip().casefold() for e in rows if e['harness']['kind']!='direct' for i,m in enumerate(e['messages'])
       if m['role']=='user' and not (i and e['messages'][i-1]['role']=='assistant' and not e['messages'][i-1].get('tool_calls') and e['messages'][i-1]['content'].endswith('?'))]
    rq=Counter(q)
    call_sets=[{t['concept'] for t in e['grade']['turns'] if t['mode']=='call'} for e in rows if any(t['mode']=='call' for t in e['grade']['turns'])]
    everyday={c.key for c in CONCEPTS.values() if c.kind=='action' and 'ref' not in c.slots}
    attributes={c.key for c in CONCEPTS.values() if c.kind=='field' and 'ref' in c.slots}
    return dict(call_episodes=len(call_sets),everyday_episodes=sum(bool(s&everyday) for s in call_sets),
                attribute_by_id_episodes=sum(bool(s&attributes) for s in call_sets),five_to_eight_tools=sum(len(a['offered'])>=5 for a in h),
                everyday_target_concepts=len(everyday&target),episodes=len(rows),kinds=counts(a['kind'] for a in h),domains=counts(a['domain'] for a in h),tool_counts=counts(len(a['offered']) for a in h),
                naming_conventions=counts(s for a in h for _,_,s in a['offered']),result_shapes=counts(s for a in h for s in a['shapes']),
                unique_tool_names=len({n for a in h for n,_,_ in a['offered']}),called_concepts=len(target),
                systems=fraction,episode_tokens=hist([n for n,_ in lengths]),tool_tokens=hist([n for _,n in lengths]),
                repeated_user_turns=len(q)-len(set(q)),total_user_turns=len(q),most_repeated=rq.most_common(8),observed_request_patterns={k:len(v) for k,v in sorted(p.items())},
                direct_source_families=counts(a['replay']['family'] for a in h if 'replay' in a),
                direct_second_replays=sum(a['replay'].get('replay_round',0) for a in h if 'replay' in a),
                direct_unique_sources=len({a['replay']['id'] for a in h if 'replay' in a}))

def episode_key(e):
    return hashlib.sha256(canon({'tools':e['tools'],'messages':e['messages']}).encode()).hexdigest()

def build(n,seed,part='',train_seed=None,mix=None,avoid=None,direct_files=()):
    """part='' writes train.jsonl + heldout.jsonl. part='-b' writes train-b.jsonl from train_seed, regenerates the
    held-out groups from `seed` exactly as part A and asserts they match heldout.jsonl byte for byte, and rejects any
    train episode identical (tools + messages) to one in `avoid`."""
    base=dict(MIX); mix=dict(mix or MIX); avoid_keys=set()
    if avoid:
        avoidq=set()
        with open(avoid) as f:
            for l in f:
                e=json.loads(l);avoid_keys.add(episode_key(e))
                # Direct replays reuse a fixed bank; clarify openers are short by design ("I need a timer.").
                if e['harness']['kind'] not in ('direct','clarify'):avoidq.add(next(m['content'] for m in e['messages'] if m['role']=='user').strip().casefold())
    OUT.mkdir(parents=True,exist_ok=True)
    codec=codec_for(MODEL);r=random.Random(seed);bank=DirectPool(direct_bank(codec,direct_files),r)
    if not bank.all:
        # No direct-reply source: give its share to single calls (eval and train alike).
        for m in (base,mix): m['single']+=m.pop('direct',0)
    used=set();trainargs=set();traincalled=set(); splits={};stats={}
    evalargs=set(); evalqs=set(); evalcalled=set()
    for group,total in [('unseen',600),('seen_new',150),('train',n)]:
        # Keep eval stable when the requested train size changes (its bank and
        # seen-concept eligibility still depend on the verified train part).
        r=random.Random(seed+{'train':0,'unseen':31,'seen_new':32}[group])
        if group=='train' and train_seed is not None:
            r=random.Random(train_seed); bank.queue.sort(key=lambda x:(x[0],x[1][1])); random.Random(train_seed+7).shuffle(bank.queue)
        pool=POOLS[group=='unseen']
        if group=='seen_new' and traincalled:pool=[c for c in pool if c.key in traincalled]
        fields=[c for c in pool if c.kind=='field'];chainable=[c for c in fields if c.slots==('ref',)]
        actions=[c for c in pool if c.kind=='action' and 'ref' not in c.slots]
        missing=[c for c in actions if c.op in ACTION_MISSING]
        counts={k:total*v//100 for k,v in (mix if group=='train' else base).items()}
        counts['single']+=total-sum(counts.values())
        kinds=[k for k,num in counts.items() for _ in range(num)];r.shuffle(kinds)
        todo=[c for c in pool if group!='seen_new' or c.slots];r.shuffle(todo)
        rows=[];lengths=[]
        high=set(r.sample(range(total),round(.25*total)))
        for i,kind in enumerate(kinds):
            limit=r.choices([5,6,7,8],[5,4,3,2])[0] if i in high else r.choices([1,2,3,4],[2,4,3,2])[0]
            for attempt in range(1500):
                cover=kind=='single' and bool(todo) and i not in high
                if attempt and attempt%75==0 and i in high:limit=r.choice([5,6,7,8])
                if kind=='chain': c=r.choice(chainable)
                elif kind=='clarify':c=r.choices(missing,[1 if x.op=='start countdown' else 4 for x in missing])[0] if r.random()<.90 else r.choice(fields)
                elif cover:c=todo[-1]
                # Train only (held-out stays fixed): keep attribute-by-ID lookups near 20%.
                elif kind in ('single','followup','competition','error'):c=r.choice(fields) if group=='train' and r.random()<.20 else r.choice(actions)
                else:c=r.choice(pool)
                e=make(r,i,kind,group,bank,c,codec,limit)
                if e is None:continue
                queries=[m['content'].strip().casefold() for m in e['messages'] if m['role']=='user']
                if queries[0] in used and kind!='clarify' and not (kind=='direct' and e['harness']['replay']['replay_round']): continue
                if group=='seen_new' and any(not t['calls'][0]['arguments'] for t in e['grade']['turns'] if t['mode']=='call'):continue
                if group=='train' and (set(provenance(e))&evalargs or queries[0] in evalqs):continue
                if group=='train' and avoid_keys and (episode_key(e) in avoid_keys or (kind not in ('direct','clarify') and c.slots and queries[0] in avoidq)):continue
                if group=='train' and kind=='clarify' and queries[0] in used and len(set(queries))==1:continue
                # A short literal result can normalize whitespace or punctuation on this
                # tokenizer. Reject unrepresentable candidates before final validation.
                lengths0=validate(e,codec)
                if lengths0[0]>700:continue
                rows.append(e);lengths.append(lengths0);used.add(queries[0])
                if group!='train':evalqs.add(queries[0])
                if group=='seen_new':evalargs.update(provenance(e));evalcalled.update(k for k,_ in provenance(e))
                if group=='train':
                    trainargs.update(provenance(e));traincalled.update(k for k,v in provenance(e))
                if cover:todo.pop()
                break
            else:raise RuntimeError(f'{group} {i} {kind}: exhausted generation attempts on {c.key} at menu size {limit}')
        stats[group]=summary(rows,lengths)
        assert stats[group]['repeated_user_turns']/stats[group]['total_user_turns']<.04, (group,stats[group]['repeated_user_turns'],stats[group]['total_user_turns'],stats[group]['most_repeated'])
        if group=='train' and n>=2000: assert {c.key for c in POOLS[False]}<=traincalled
        splits[group]=rows
    assert evalcalled<=traincalled and not trainargs&evalargs
    train_names={a[0] for e in splits['train'] for a in e['harness']['offered'] if a[1] in CONCEPTS}
    unseen_names={a[0] for e in splits['unseen'] for a in e['harness']['offered'] if a[1] in CONCEPTS}
    assert not train_names&unseen_names,train_names&unseen_names
    held=''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in splits['unseen']+splits['seen_new'])
    if part:
        assert held==(OUT/'heldout.jsonl').read_text(),'held-out differs from heldout.jsonl'
        for e in splits['train']:e['id']=e['id'].replace('train-','train'+part+'-',1)
    else:(OUT/'heldout.jsonl').write_text(held)
    with (OUT/f'train{part}.jsonl').open('w') as f:
        for e in splits['train']:f.write(json.dumps(e,ensure_ascii=False)+'\n')
    stats['seed']=seed;stats['train_seed']=seed if train_seed is None else train_seed;stats['train_mix']=mix
    (OUT/f'stats{part}.json').write_text(json.dumps(stats,indent=2)+'\n')
    samples=['# Generic tool training samples']
    for kind in mix:
        for e in random.Random(118).sample([e for e in splits['train'] if e['harness']['kind']==kind],3):
            samples+=['',f"## {kind} · {e['id']}",'','```json',json.dumps({'tools':e['tools'],'messages':e['messages']},ensure_ascii=False,indent=2),'```']
    (OUT/f'SAMPLES{part}.md').write_text('\n'.join(samples)+'\n')
    print(json.dumps({k:{a:v for a,v in data.items() if a in ('kinds','episodes','episode_tokens','called_concepts','systems','direct_source_families')} for k,data in stats.items() if isinstance(data,dict)},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default=str(OUT),help='output folder')
    ap.add_argument('--model',required=True,help='checkpoint folder or tokenizer.model (codec round-trip checks)')
    ap.add_argument('--direct-file',action='append',default=[],help='JSONL of plain chat episodes to replay (optional, repeatable)')
    ap.add_argument('--train',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=126042)
    ap.add_argument('--part',default='',help="'' (A: train + heldout) or e.g. '-b'")
    ap.add_argument('--train-seed',type=int)
    ap.add_argument('--direct',type=int,help='direct share in percent; the difference goes to single')
    ap.add_argument('--avoid',help='jsonl whose episodes must not be repeated exactly')
    args=ap.parse_args();mix=dict(MIX);OUT=Path(args.out);MODEL=args.model
    if args.direct is not None:mix['single']+=mix['direct']-args.direct;mix['direct']=args.direct
    build(args.train,args.seed,args.part,args.train_seed,mix,args.avoid,args.direct_file)
